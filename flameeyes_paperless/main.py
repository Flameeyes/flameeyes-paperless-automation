# SPDX-FileCopyrightText: 2024 Diego Elio Pettenò
#
# SPDX-License-Identifier: MIT

import asyncio
import dataclasses
import re
from collections.abc import Sequence
from datetime import date, datetime
from functools import wraps
from pathlib import Path
from typing import Any

import click
import click_log
from pdfrename.renamers import load_all_renamers

from .config import Config
from .identify import identify_document
from .llm import VlmTimings
from .session import ObjectNotFound, PaperlessSession
from .utils import (
    LOGGER,
    ensure_account_custom_fields,
    lookup_account_custom_fields,
    to_slug,
)
from .vision import (
    FieldResult,
    cluster_with_llm,
    compare_results,
    document_to_vision_components,
    export_training_example,
    extract_with_vision,
    vision_identify_document,
)

click_log.basic_config(LOGGER)


def coro(func):
    """Decorator to turn an async coroutine into a sync function by running it with asyncio.run.

    The returned callable is synchronous so it can be used as a Click command handler.
    """

    @wraps(func)
    def _sync(*args, **kwargs):
        return asyncio.run(func(*args, **kwargs))

    return _sync


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Options:
    execute: bool


@click.group()
@click_log.simple_verbosity_option(LOGGER)
@click.option(
    "--execute / --no-execute",
    is_flag=True,
    default=False,
    help="If using --execute, automation will apply the configured rules.",
)
@click.pass_context
def main(ctx: click.Context, *, execute: bool) -> None:
    ctx.obj = Options(execute=execute)


@main.command()
@click.pass_context
@coro
async def ensure_setup(ctx: click.Context) -> None:
    execute = ctx.obj.execute
    cfg = Config.from_file()

    async with PaperlessSession(cfg) as s:
        try:
            all_access_group = await s.default_access_group()
        except ObjectNotFound as e:
            raise click.ClickException(
                f"Unable to find default object owner or access groups: {e}. Aborting."
            ) from e

        # Now we make sure that all the existing tags, correspondent, and document types
        # have no owner, with the default access group having change permissions.
        async for tag in s.tags(full_permissions=True):
            changed = False
            assert tag.actual_permissions is not None
            if all_access_group.id not in tag.actual_permissions.change.groups:
                LOGGER.info(f"We should add {all_access_group.name} to '{tag.name}'")
                changed = True
            if tag.owner is not None:
                LOGGER.info(f"We should remove owner of the tag '{tag.name}'")
                changed = True

            if execute and changed:
                tag.owner = None
                tag.actual_permissions.change.groups.add(all_access_group.id)
                await s.update_tag(tag)

        async for correspondent in s.correspondents(full_permissions=True):
            changed = False
            assert correspondent.actual_permissions is not None
            if (
                all_access_group.id
                not in correspondent.actual_permissions.change.groups
            ):
                LOGGER.info(
                    f"We should add {all_access_group.name} to '{correspondent.name}'"
                )
                changed = True
            if correspondent.owner is not None:
                LOGGER.info(
                    f"We should remove owner of the correspondent '{correspondent.name}'"
                )
                changed = True

            if execute and changed:
                correspondent.owner = None
                correspondent.actual_permissions.change.groups.add(all_access_group.id)
                await s.update_correspondent(correspondent)

        async for document_type in s.document_types(full_permissions=True):
            changed = False
            assert document_type.actual_permissions is not None
            if (
                all_access_group.id
                not in document_type.actual_permissions.change.groups
            ):
                LOGGER.info(
                    f"We should add {all_access_group.name} to '{document_type.name}'"
                )
                changed = True
            if document_type.owner is not None:
                LOGGER.info(
                    f"We should remove owner of the document type '{document_type.name}'"
                )
                changed = True

            if execute and changed:
                document_type.owner = None
                document_type.actual_permissions.change.groups.add(all_access_group.id)
                await s.update_document_type(document_type)

        # Now we make sure that the configured objects actually exist.
        for tag_name in cfg.predefined_tags.values():
            assert isinstance(tag_name, str)
            try:
                await s.lookup_tag(tag_name)
            except ObjectNotFound:
                if execute:
                    await s.new_tag(tag_name, to_slug(tag_name))
                else:
                    LOGGER.info(f"We should create the tag '{tag_name}'")

        # This creates the custom fields if we didn't have them already.
        try:
            await lookup_account_custom_fields(s)
        except ObjectNotFound:
            if execute:
                await ensure_account_custom_fields(s)
            else:
                LOGGER.info("We should create the account custom field tags.")


@main.command
@click.pass_context
@click.argument(
    "documents",
    type=str,
    required=False,
    nargs=-1,
)
@click.option(
    "--correspondent", type=str, default=None, help="Filter by correspondent name."
)
@click.option(
    "--document-type", type=str, default=None, help="Filter by document type name."
)
@click.option(
    "--tag",
    "tags",
    type=str,
    multiple=True,
    help="Filter to documents with this tag (repeatable; all must match).",
)
@click.option(
    "--exclude-tag",
    "exclude_tags",
    type=str,
    multiple=True,
    help="Exclude documents with this tag (repeatable; any match excludes).",
)
@click.option(
    "--added-after",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    default=None,
    help="Filter to documents added on or after DATE (YYYY-MM-DD).",
)
@click.option(
    "--added-before",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    default=None,
    help="Filter to documents added on or before DATE (YYYY-MM-DD).",
)
@click.option(
    "--created-after",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    default=None,
    help="Filter to documents created on or after DATE (YYYY-MM-DD).",
)
@click.option(
    "--created-before",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    default=None,
    help="Filter to documents created on or before DATE (YYYY-MM-DD).",
)
@click.option(
    "--exclude-identified / --no-exclude-identified",
    is_flag=True,
    default=True,
    help="Whether to exclude documents already tagged as identified.",
)
@click.option(
    "--exclude-scanned / --no-exclude-scanned",
    is_flag=True,
    default=True,
    help="Whether to exclude documents tagged as scanned.",
)
@click.option(
    "--only-inbox / --no-only-inbox",
    is_flag=True,
    default=True,
    help="Whether to only process documents tagged with the configured inbox tag.",
)
@coro
async def identify(
    ctx,
    *,
    documents: Sequence[str],
    correspondent: str | None,
    document_type: str | None,
    tags: Sequence[str],
    exclude_tags: Sequence[str],
    added_after,
    added_before,
    created_after,
    created_before,
    exclude_identified: bool,
    exclude_scanned: bool,
    only_inbox: bool,
) -> None:
    """Identify documents by ID/URL, or by searching with filters.

    Without document IDs, documents are searched for, by default restricted
    to the inbox and excluding documents already identified or scanned.
    """
    filter_opts = (
        correspondent,
        document_type,
        tags,
        exclude_tags,
        added_after,
        added_before,
        created_after,
        created_before,
    )
    has_filters = any(v is not None and v != () for v in filter_opts)

    has_explicit_defaults = any(
        ctx.get_parameter_source(name) != click.core.ParameterSource.DEFAULT
        for name in ("exclude_identified", "exclude_scanned", "only_inbox")
    )

    if documents and (has_filters or has_explicit_defaults):
        raise click.UsageError(
            "Provide either document IDs/URLs or filter options, not both."
        )

    execute = ctx.obj.execute
    load_all_renamers()
    cfg = Config.from_file()

    if not documents and only_inbox and "inbox" not in cfg.predefined_tags:
        raise click.UsageError(
            "Unable to use --only-inbox if no inbox tag is configured."
        )

    if not documents and exclude_identified and "identified" not in cfg.predefined_tags:
        LOGGER.warning("No identified tag present, will not exclude any document.")

    async with PaperlessSession(cfg) as s:
        if documents:
            doc_url_pattern = re.compile(
                rf"^{cfg.url}/?documents/(?P<document_id>\d+)(/.*)?",
            )
            for doc_ref in documents:
                try:
                    document_id = int(doc_ref)
                except ValueError:
                    if not (m := doc_url_pattern.fullmatch(doc_ref)):
                        raise click.UsageError(
                            f"Argument '{doc_ref}' is not recognized!"
                        )
                    document_id = int(m.group("document_id"))

                doc = await s.lookup_document(document_id)
                LOGGER.info(f"Found document: {doc.title}")
                await identify_document(execute=execute, session=s, doc=doc)
        else:
            correspondent_id = None
            if correspondent is not None:
                correspondent_id = (await s.lookup_correspondent(correspondent)).id

            document_type_id = None
            if document_type is not None:
                document_type_id = (await s.lookup_document_type(document_type)).id

            tag_names = list(tags)
            excluded_tag_names = list(exclude_tags)

            if only_inbox:
                tag_names.append(cfg.predefined_tags["inbox"])
            if exclude_identified and "identified" in cfg.predefined_tags:
                excluded_tag_names.append(cfg.predefined_tags["identified"])
            if exclude_scanned and "scanned" in cfg.predefined_tags:
                excluded_tag_names.append(cfg.predefined_tags["scanned"])

            tag_ids = {(await s.lookup_tag(name)).id for name in tag_names}
            excluded_tag_ids = {
                (await s.lookup_tag(name)).id for name in excluded_tag_names
            }

            doc_ids = await s.document_ids_by_filters(
                correspondent_id=correspondent_id,
                document_type_id=document_type_id,
                tag_ids=tag_ids,
                excluded_tag_ids=excluded_tag_ids,
                added_after=date.fromisoformat(added_after.strftime("%Y-%m-%d"))
                if added_after
                else None,
                added_before=date.fromisoformat(added_before.strftime("%Y-%m-%d"))
                if added_before
                else None,
                created_after=date.fromisoformat(created_after.strftime("%Y-%m-%d"))
                if created_after
                else None,
                created_before=date.fromisoformat(created_before.strftime("%Y-%m-%d"))
                if created_before
                else None,
            )

            for doc_id in doc_ids:
                doc = await s.lookup_document(doc_id)
                LOGGER.info(f"Found document: {doc.title}")
                await identify_document(execute=execute, session=s, doc=doc)


@main.command
@click.option(
    "--exclude-identified / --no-exclude-identified",
    is_flag=True,
    default=True,
    help="Whether to exclude documents already tagged as identified.",
)
@click.option(
    "--exclude-scanned / --no-exclude-scanned",
    is_flag=True,
    default=True,
    help="Whether to exclude documents tagged as scanned.",
)
@click.option(
    "--only-inbox / --no-only-inbox",
    is_flag=True,
    default=True,
    help="Whether to only process documents tagged with the configured inbox tag.",
)
@click.pass_context
@coro
async def identify_all(
    ctx, *, exclude_identified: bool, exclude_scanned: bool, only_inbox: bool
) -> None:
    execute = ctx.obj.execute
    load_all_renamers()
    cfg = Config.from_file()

    if only_inbox and "inbox" not in cfg.predefined_tags:
        raise click.UsageError(
            "Unable to use --only-inbox if no inbox tag is configured."
        )

    if exclude_identified and "identified" not in cfg.predefined_tags:
        LOGGER.warning("No identified tag present, will not exclude any document.")

    checkpoint_file = Path("./paperless-automation-checkpoint")

    try:
        last_highest_id = int(checkpoint_file.read_text())
    except Exception:
        last_highest_id = -1

    async with PaperlessSession(cfg) as s:
        required_tags = []
        excluded_tags = []

        if only_inbox:
            inbox_tag = await s.lookup_tag(cfg.predefined_tags["inbox"])
            required_tags.append(inbox_tag)

        if exclude_identified and "identified" in cfg.predefined_tags:
            identified_tag = await s.lookup_tag(cfg.predefined_tags["identified"])
            excluded_tags.append(identified_tag)

        if exclude_scanned and "scanned" in cfg.predefined_tags:
            scanned_tag = await s.lookup_tag(cfg.predefined_tags["scanned"])
            excluded_tags.append(scanned_tag)

        try:
            async for doc_id in s.search_documents(
                required_tags=required_tags if required_tags else None,
                excluded_tags=excluded_tags if excluded_tags else None,
            ):
                if doc_id <= last_highest_id:
                    continue

                doc = await s.lookup_document(doc_id)
                await identify_document(execute=execute, session=s, doc=doc)

                last_highest_id = max(doc.id, last_highest_id)
        finally:
            checkpoint_file.write_text(f"{last_highest_id}")


@main.command
@click.option(
    "--only-inbox / --no-only-inbox",
    is_flag=True,
    default=True,
    help="Whether to only process documents tagged with the configured inbox tag.",
)
@click.pass_context
@coro
async def sort_scanned(ctx, *, only_inbox: bool) -> None:
    execute = ctx.obj.execute
    load_all_renamers()
    cfg = Config.from_file()

    if only_inbox and "inbox" not in cfg.predefined_tags:
        raise click.UsageError(
            "Unable to use --only-inbox if no inbox tag is configured."
        )

    if not cfg.scan_software:
        raise click.UsageError(
            "Unable to sort scanned documents if no scan software is defined."
        )

    async with PaperlessSession(cfg) as s:
        if only_inbox:
            inbox_tag = await s.lookup_tag(cfg.predefined_tags["inbox"])
        else:
            inbox_tag = None

        if "scanned" in cfg.predefined_tags:
            scanned_tag = await s.lookup_tag(cfg.predefined_tags["scanned"])
        else:
            scanned_tag = None

        if "scanned" in cfg.predefined_storage_paths:
            scanned_storage_path = (
                await s.lookup_storage_path(cfg.predefined_storage_paths["scanned"])
            ).id
        else:
            scanned_storage_path = None

        if "unsorted" in cfg.predefined_storage_paths:
            unsorted_storage_path = (
                await s.lookup_storage_path(cfg.predefined_storage_paths["unsorted"])
            ).id
        else:
            unsorted_storage_path = None

        async for doc in s.documents(
            required_tags=(inbox_tag,) if inbox_tag else None,
            excluded_tags=(scanned_tag,) if scanned_tag else None,
        ):
            metadata = await s.retrieve_document_metadata(doc.id)
            producer = metadata.original_producer

            if not (producer and any(sw in producer for sw in cfg.scan_software)):
                continue

            if scanned_tag is not None:
                doc.tags.append(scanned_tag.id)

            if doc.storage_path is None or (
                scanned_storage_path is not None
                and doc.storage_path == unsorted_storage_path
            ):
                doc.storage_path = scanned_storage_path

            if execute:
                await s.update_document(doc)
                LOGGER.info(f"Document {doc.id} '{doc.title}' updated.")


def _parse_document_ref(doc_ref: str, doc_url_pattern: re.Pattern[str]) -> int:
    """Parse a document reference (ID or Paperless URL) to a document ID."""
    try:
        return int(doc_ref)
    except ValueError:
        if not (m := doc_url_pattern.fullmatch(doc_ref)):
            raise click.UsageError(f"Argument '{doc_ref}' is not recognized!")
        return int(m.group("document_id"))


@main.command("vision-identify")
@click.pass_context
@click.argument(
    "documents",
    type=str,
    required=False,
    nargs=-1,
)
@click.option(
    "--correspondent", type=str, default=None, help="Filter by correspondent name."
)
@click.option(
    "--document-type", type=str, default=None, help="Filter by document type name."
)
@click.option(
    "--tag",
    "tags",
    type=str,
    multiple=True,
    help="Filter to documents with this tag (repeatable; all must match).",
)
@click.option(
    "--exclude-tag",
    "exclude_tags",
    type=str,
    multiple=True,
    help="Exclude documents with this tag (repeatable; any match excludes).",
)
@click.option(
    "--added-after",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    default=None,
    help="Filter to documents added on or after DATE (YYYY-MM-DD).",
)
@click.option(
    "--added-before",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    default=None,
    help="Filter to documents added on or before DATE (YYYY-MM-DD).",
)
@click.option(
    "--created-after",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    default=None,
    help="Filter to documents created on or after DATE (YYYY-MM-DD).",
)
@click.option(
    "--created-before",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    default=None,
    help="Filter to documents created on or before DATE (YYYY-MM-DD).",
)
@click.option(
    "--exclude-identified / --no-exclude-identified",
    is_flag=True,
    default=True,
    help="Whether to exclude documents already tagged as identified.",
)
@click.option(
    "--require-scanned / --no-require-scanned",
    is_flag=True,
    default=True,
    help="Whether to require documents to be tagged as scanned.",
)
@click.option(
    "--only-inbox / --no-only-inbox",
    is_flag=True,
    default=True,
    help="Whether to only process documents tagged with the configured inbox tag.",
)
@coro
async def vision_identify(
    ctx: click.Context,
    *,
    documents: Sequence[str],
    correspondent: str | None,
    document_type: str | None,
    tags: Sequence[str],
    exclude_tags: Sequence[str],
    added_after: datetime | None,
    added_before: datetime | None,
    created_after: datetime | None,
    created_before: datetime | None,
    exclude_identified: bool,
    require_scanned: bool,
    only_inbox: bool,
) -> None:
    """Identify documents using computer vision (VLM) extraction.

    Without document IDs, documents are searched for, by default restricted
    to the inbox, requiring the scanned tag and excluding documents already
    identified.
    """
    filter_opts = (
        correspondent,
        document_type,
        tags,
        exclude_tags,
        added_after,
        added_before,
        created_after,
        created_before,
    )
    has_filters = any(v is not None and v != () for v in filter_opts)

    has_explicit_defaults = any(
        ctx.get_parameter_source(name) != click.core.ParameterSource.DEFAULT
        for name in ("exclude_identified", "require_scanned", "only_inbox")
    )

    if documents and (has_filters or has_explicit_defaults):
        raise click.UsageError(
            "Provide either document IDs/URLs or filter options, not both."
        )

    execute = ctx.obj.execute
    cfg = Config.from_file()

    if not documents:
        if only_inbox and "inbox" not in cfg.predefined_tags:
            raise click.UsageError(
                "Unable to use --only-inbox if no inbox tag is configured."
            )

        if require_scanned and "scanned" not in cfg.predefined_tags:
            raise click.UsageError(
                "Unable to use --require-scanned if no scanned tag is configured."
            )

    async def process(s: PaperlessSession, doc) -> None:
        LOGGER.info(f"Found document: {doc.title}")
        if identified_doc := await vision_identify_document(
            execute=execute, session=s, doc=doc
        ):
            if execute:
                await s.update_document(identified_doc)
                LOGGER.info(f"Document '{doc.title}' updated.")

    async with PaperlessSession(cfg) as s:
        if documents:
            doc_url_pattern = re.compile(
                rf"^{cfg.url}/?documents/(?P<document_id>\d+)(/.*)?"
            )
            for doc_ref in documents:
                document_id = _parse_document_ref(doc_ref, doc_url_pattern)
                await process(s, await s.lookup_document(document_id))
            return

        correspondent_id = None
        if correspondent is not None:
            correspondent_id = (await s.lookup_correspondent(correspondent)).id

        document_type_id = None
        if document_type is not None:
            document_type_id = (await s.lookup_document_type(document_type)).id

        tag_names = list(tags)
        excluded_tag_names = list(exclude_tags)

        if only_inbox:
            tag_names.append(cfg.predefined_tags["inbox"])
        if require_scanned:
            tag_names.append(cfg.predefined_tags["scanned"])
        if exclude_identified:
            for key in ("vision_identified", "identified"):
                if key in cfg.predefined_tags:
                    excluded_tag_names.append(cfg.predefined_tags[key])

        tag_ids = {(await s.lookup_tag(name)).id for name in tag_names}
        excluded_tag_ids = {
            (await s.lookup_tag(name)).id for name in excluded_tag_names
        }

        def to_date(value: datetime | None) -> date | None:
            return value.date() if value else None

        doc_ids = await s.document_ids_by_filters(
            correspondent_id=correspondent_id,
            document_type_id=document_type_id,
            tag_ids=tag_ids,
            excluded_tag_ids=excluded_tag_ids,
            added_after=to_date(added_after),
            added_before=to_date(added_before),
            created_after=to_date(created_after),
            created_before=to_date(created_before),
        )

        for doc_id in doc_ids:
            await process(s, await s.lookup_document(doc_id))


@main.command("vision-identify-all")
@click.option(
    "--exclude-identified / --no-exclude-identified",
    is_flag=True,
    default=True,
    help="Whether to exclude documents already tagged as identified.",
)
@click.option(
    "--require-scanned / --no-require-scanned",
    is_flag=True,
    default=True,
    help="Whether to require documents to be tagged as scanned.",
)
@click.option(
    "--only-inbox / --no-only-inbox",
    is_flag=True,
    default=True,
    help="Whether to only process documents tagged with the configured inbox tag.",
)
@click.pass_context
@coro
async def vision_identify_all(
    ctx: click.Context,
    *,
    exclude_identified: bool,
    require_scanned: bool,
    only_inbox: bool,
) -> None:
    """Identify all scanned documents using computer vision (VLM) extraction."""
    execute = ctx.obj.execute
    cfg = Config.from_file()

    if only_inbox and "inbox" not in cfg.predefined_tags:
        raise click.UsageError(
            "Unable to use --only-inbox if no inbox tag is configured."
        )

    if require_scanned and "scanned" not in cfg.predefined_tags:
        raise click.UsageError(
            "Unable to use --require-scanned if no scanned tag is configured."
        )

    async with PaperlessSession(cfg) as s:
        required_tags = []
        excluded_tags = []

        if only_inbox:
            inbox_tag = await s.lookup_tag(cfg.predefined_tags["inbox"])
            required_tags.append(inbox_tag)

        if exclude_identified:
            if "vision_identified" in cfg.predefined_tags:
                vision_identified_tag = await s.lookup_tag(
                    cfg.predefined_tags["vision_identified"]
                )
                excluded_tags.append(vision_identified_tag)
            if "identified" in cfg.predefined_tags:
                identified_tag = await s.lookup_tag(cfg.predefined_tags["identified"])
                excluded_tags.append(identified_tag)

        if require_scanned:
            scanned_tag = await s.lookup_tag(cfg.predefined_tags["scanned"])
            required_tags.append(scanned_tag)

        async for doc in s.documents(
            required_tags=required_tags if required_tags else None,
            excluded_tags=excluded_tags if excluded_tags else None,
        ):
            if identified_doc := await vision_identify_document(
                execute=execute, session=s, doc=doc
            ):
                if execute:
                    await s.update_document(identified_doc)
                    LOGGER.info(f"Document {doc.id} '{doc.title}' updated.")


@main.command("vision-train")
@click.pass_context
@click.argument(
    "documents",
    type=str,
    required=True,
    nargs=-1,
)
@click.option(
    "--examples-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory to export training examples to. Defaults to config value.",
)
@coro
async def vision_train(
    ctx: click.Context,
    *,
    documents: Sequence[str],
    examples_dir: Path | None,
) -> None:
    """Export documents as training examples for VLM few-shot prompting.

    Uses the document's current Paperless metadata (correspondent, document type,
    custom fields) as ground truth. Pass document IDs or Paperless document URLs.
    """
    cfg = Config.from_file()
    effective_examples_dir = examples_dir or cfg.vision_examples_dir

    doc_url_pattern = re.compile(rf"^{cfg.url}/?documents/(?P<document_id>\d+)(/.*)?")

    async with PaperlessSession(cfg) as s:
        for doc_ref in documents:
            document_id = _parse_document_ref(doc_ref, doc_url_pattern)
            doc = await s.lookup_document(document_id)
            LOGGER.info(f"Exporting training example for: {doc.title} ({doc.id})")

            example_path = await export_training_example(
                session=s,
                doc=doc,
                examples_dir=effective_examples_dir,
            )
            click.echo(f"Exported: {example_path}")


@main.command("vision-benchmark")
@click.argument(
    "documents",
    type=str,
    required=True,
    nargs=-1,
)
@click.option(
    "--model",
    "models",
    type=str,
    multiple=True,
    help="Model to benchmark. Can be specified multiple times. Defaults to config.",
)
@click.pass_context
@coro
async def vision_benchmark(
    ctx: click.Context,
    *,
    documents: Sequence[str],
    models: tuple[str, ...],
) -> None:
    """Benchmark VLM extraction accuracy against already-identified documents."""
    cfg = Config.from_file()

    doc_url_pattern = re.compile(rf"^{cfg.url}/?documents/(?P<document_id>\d+)(/.*)?")

    effective_models = models if models else (cfg.vision_model,)

    # Per-model aggregate stats
    model_totals: dict[str, int] = {m: 0 for m in effective_models}
    model_matches: dict[str, int] = {m: 0 for m in effective_models}
    model_times: dict[str, list[float]] = {m: [] for m in effective_models}
    model_timings: dict[str, list[VlmTimings]] = {m: [] for m in effective_models}

    async with PaperlessSession(cfg) as s:
        for doc_ref in documents:
            document_id = _parse_document_ref(doc_ref, doc_url_pattern)
            doc = await s.lookup_document(document_id)

            expected = await document_to_vision_components(s, doc)

            click.echo(f'\nDocument {doc.id} "{doc.title}" — ground truth:')
            click.echo(
                f"  correspondent: {expected.correspondent} | "
                f"type: {expected.document_type} | "
                f"date: {expected.date}"
            )
            click.echo(
                f"  holders: {', '.join(expected.account_holders) or '(none)'} | "
                f"account: {expected.account_number} | "
                f"doc_num: {expected.document_number}"
            )

            pdf_bytes = await s.retrieve_document(doc.id, original=True)

            for model_name in effective_models:
                result, elapsed, _status, timings = await extract_with_vision(
                    pdf_bytes=pdf_bytes,
                    config=cfg,
                    model=model_name,
                )

                model_times[model_name].append(elapsed)
                if timings is not None:
                    model_timings[model_name].append(timings)

                if result is None:
                    click.echo(f"\n  {model_name} ({elapsed:.0f}s): FAILED")
                    if timings is not None:
                        click.echo(f"    {timings.summary()}")
                    fields = (
                        "correspondent",
                        "document_type",
                        "date",
                        "account_holders",
                        "account_number",
                        "document_number",
                    )
                    model_totals[model_name] += len(fields)
                    continue

                # Apply alias resolution (same as vision_identify_document)
                normalized_holders = tuple(
                    cfg.lookup_account_holder(h) for h in result.account_holders
                )
                result = dataclasses.replace(result, account_holders=normalized_holders)

                if result.correspondent:
                    result = dataclasses.replace(
                        result,
                        correspondent=cfg.lookup_correspondent(result.correspondent),
                    )

                if result.document_type:
                    result = dataclasses.replace(
                        result,
                        document_type=cfg.lookup_document_type(result.document_type),
                    )

                comparison = compare_results(result, expected)
                model_totals[model_name] += len(comparison)
                model_matches[model_name] += sum(
                    1
                    for r in comparison.values()
                    if r in (FieldResult.MATCH, FieldResult.BOTH_NULL)
                )

                click.echo(f"\n  {model_name} ({elapsed:.0f}s):")
                if timings is not None:
                    click.echo(f"    {timings.summary()}")
                line_parts: list[str] = []
                for field_name, field_result in comparison.items():
                    part = f"{field_name}: {field_result.value.upper()}"
                    if field_result == FieldResult.MISMATCH:
                        got = getattr(result, field_name)
                        part += f" (got {got})"
                    line_parts.append(part)
                # Print in two rows of three
                click.echo(f"    {line_parts[0]}  {line_parts[1]}  {line_parts[2]}")
                if len(line_parts) > 3:
                    click.echo(f"    {'  '.join(line_parts[3:])}")

    # Summary
    if len(documents) > 1 or len(effective_models) > 1:
        click.echo(f"\nSummary ({len(documents)} documents):")
        click.echo(
            f"  {'Model':<25} | {'Accuracy':>15} | {'Avg Time':>10} | "
            f"{'Avg Load':>10} | {'Avg Prompt':>10} | {'Prompt t/s':>10} | "
            f"{'Gen t/s':>8}"
        )
        for model_name in effective_models:
            total = model_totals[model_name]
            matched = model_matches[model_name]
            pct = (matched / total * 100) if total else 0
            times = model_times[model_name]
            avg_time = sum(times) / len(times) if times else 0
            accuracy = f"{matched}/{total} ({pct:.0f}%)"

            timings_list = model_timings[model_name]
            count = len(timings_list) or 1
            avg_load = sum(t.load_seconds or 0 for t in timings_list) / count
            prompt_seconds = sum(t.prompt_eval_seconds or 0 for t in timings_list)
            prompt_tokens = sum(t.prompt_tokens or 0 for t in timings_list)
            eval_seconds = sum(t.eval_seconds or 0 for t in timings_list)
            eval_tokens = sum(t.eval_tokens or 0 for t in timings_list)
            avg_prompt = prompt_seconds / count
            prompt_rate = prompt_tokens / prompt_seconds if prompt_seconds else 0
            eval_rate = eval_tokens / eval_seconds if eval_seconds else 0

            click.echo(
                f"  {model_name:<25} | {accuracy:>15} | {avg_time:>8.0f}s | "
                f"{avg_load:>8.1f}s | {avg_prompt:>8.1f}s | {prompt_rate:>10.0f} | "
                f"{eval_rate:>8.1f}"
            )


@main.command("merge-correspondents")
@click.pass_context
@click.option(
    "--into",
    "destination_id",
    type=int,
    required=True,
    help="ID of the correspondent to merge into.",
)
@click.argument("source_ids", type=int, nargs=-1, required=True)
@coro
async def merge_correspondents(
    ctx: click.Context, *, destination_id: int, source_ids: Sequence[int]
) -> None:
    """Merge one or more correspondents into a destination correspondent.

    Reassigns all documents from each SOURCE_ID correspondent to the --into
    correspondent, then deletes the now-empty source correspondents.
    """
    execute = ctx.obj.execute
    cfg = Config.from_file()

    async with PaperlessSession(cfg) as s:
        destination = await s.lookup_correspondent_by_id(destination_id)
        click.echo(f"Destination: [{destination.id}] {destination.name}")

        for source_id in source_ids:
            source = await s.lookup_correspondent_by_id(source_id)
            click.echo(f"Merging [{source.id}] {source.name} → {destination.name}")

            count = 0
            async for doc in s.documents_by_correspondent(source_id):
                doc.correspondent = destination_id
                count += 1
                if execute:
                    await s.update_document(doc)
                    LOGGER.info(
                        "Document %d reassigned to %s", doc.id, destination.name
                    )
                else:
                    LOGGER.info(
                        "Would reassign document %d to %s", doc.id, destination.name
                    )

            click.echo(f"  {count} document(s) reassigned.")

            if execute:
                await s.delete_correspondent(source_id)
                click.echo(f"  Deleted correspondent [{source_id}] {source.name}.")
            else:
                click.echo(f"  Would delete correspondent [{source_id}] {source.name}.")


@main.command("merge-tags")
@click.pass_context
@click.option(
    "--into",
    "destination_id",
    type=int,
    required=True,
    help="ID of the tag to merge into.",
)
@click.argument("source_ids", type=int, nargs=-1, required=True)
@coro
async def merge_tags(
    ctx: click.Context, *, destination_id: int, source_ids: Sequence[int]
) -> None:
    """Merge one or more tags into a destination tag.

    Reassigns all documents from each SOURCE_ID tag to the --into tag (adding
    the destination tag and removing the source tag), then deletes the
    now-empty source tags.
    """
    execute = ctx.obj.execute
    cfg = Config.from_file()

    async with PaperlessSession(cfg) as s:
        destination = await s.lookup_tag_by_id(destination_id)
        click.echo(f"Destination: [{destination.id}] {destination.name}")

        for source_id in source_ids:
            source = await s.lookup_tag_by_id(source_id)
            click.echo(f"Merging [{source.id}] {source.name} → {destination.name}")

            count = 0
            async for doc in s.documents_by_tag_id(source_id):
                doc.tags = [t for t in doc.tags if t != source_id]
                if destination_id not in doc.tags:
                    doc.tags.append(destination_id)
                count += 1
                if execute:
                    await s.update_document(doc)
                    LOGGER.info("Document %d retagged to %s", doc.id, destination.name)
                else:
                    LOGGER.info(
                        "Would retag document %d to %s", doc.id, destination.name
                    )

            click.echo(f"  {count} document(s) retagged.")

            if execute:
                await s.delete_tag(source_id)
                click.echo(f"  Deleted tag [{source_id}] {source.name}.")
            else:
                click.echo(f"  Would delete tag [{source_id}] {source.name}.")


@main.command("merge-document-types")
@click.pass_context
@click.option(
    "--into",
    "destination_id",
    type=int,
    required=True,
    help="ID of the document type to merge into.",
)
@click.argument("source_ids", type=int, nargs=-1, required=True)
@coro
async def merge_document_types(
    ctx: click.Context, *, destination_id: int, source_ids: Sequence[int]
) -> None:
    """Merge one or more document types into a destination document type.

    Reassigns all documents from each SOURCE_ID document type to the --into
    document type, then deletes the now-empty source document types.
    """
    execute = ctx.obj.execute
    cfg = Config.from_file()

    async with PaperlessSession(cfg) as s:
        destination = await s.lookup_document_type_by_id(destination_id)
        click.echo(f"Destination: [{destination.id}] {destination.name}")

        for source_id in source_ids:
            source = await s.lookup_document_type_by_id(source_id)
            click.echo(f"Merging [{source.id}] {source.name} → {destination.name}")

            count = 0
            async for doc in s.documents_by_document_type(source_id):
                doc.document_type = destination_id
                count += 1
                if execute:
                    await s.update_document(doc)
                    LOGGER.info(
                        "Document %d reclassified to %s", doc.id, destination.name
                    )
                else:
                    LOGGER.info(
                        "Would reclassify document %d to %s", doc.id, destination.name
                    )

            click.echo(f"  {count} document(s) reclassified.")

            if execute:
                await s.delete_document_type(source_id)
                click.echo(f"  Deleted document type [{source_id}] {source.name}.")
            else:
                click.echo(f"  Would delete document type [{source_id}] {source.name}.")


async def _count_entity_docs(
    session: PaperlessSession,
    entity_type: str,
    entity_id: int,
    identified_tag_id: int | None,
    vision_tag_id: int | None,
) -> tuple[int, int, int]:
    """Return (deterministic_count, vision_count, total_count) for an entity."""
    if entity_type in ("correspondent", "document_type"):
        base: dict[str, str] = {f"{entity_type}__id": str(entity_id)}
        total = await session.count_documents(**base)
        det = (
            await session.count_documents(**base, tags__id__in=str(identified_tag_id))
            if identified_tag_id is not None
            else 0
        )
        vis = (
            await session.count_documents(**base, tags__id__in=str(vision_tag_id))
            if vision_tag_id is not None
            else 0
        )
    else:  # tag: must AND with the identification tags using tags__id__all
        total = await session.count_documents(tags__id__in=str(entity_id))
        det = (
            await session.count_documents(
                tags__id__all=f"{entity_id},{identified_tag_id}"
            )
            if identified_tag_id is not None
            else 0
        )
        vis = (
            await session.count_documents(tags__id__all=f"{entity_id},{vision_tag_id}")
            if vision_tag_id is not None
            else 0
        )
    return det, vis, total


async def _process_duplicate_cluster(
    *,
    session: PaperlessSession,
    entity_type: str,
    cluster: list[Any],
    identified_tag_id: int | None,
    vision_tag_id: int | None,
    execute: bool,
) -> None:
    """Score, display, and interactively merge one cluster of duplicate entities."""
    scored: list[tuple[Any, int, int, int]] = []
    for entity in cluster:
        det, vis, total = await _count_entity_docs(
            session, entity_type, entity.id, identified_tag_id, vision_tag_id
        )
        scored.append((entity, det, vis, total))

    # Most deterministic docs → canonical; break ties by total docs then lower ID (older)
    scored.sort(key=lambda x: (-x[1], -x[3], x[0].id))
    canonical, canonical_det, canonical_vis, canonical_total = scored[0]

    type_label = entity_type.replace("_", " ")
    click.echo(f"\nPotential duplicate {type_label}s:")
    for entity, det, vis, total in scored:
        marker = " [canonical]" if entity is canonical else ""
        click.echo(
            f"  • {entity.name} — {total} doc(s)"
            f" ({det} deterministic, {vis} vision){marker}"
        )

    for dupe, det, vis, total in scored[1:]:
        if not click.confirm(f"Merge '{dupe.name}' into '{canonical.name}'?"):
            continue

        count = 0
        if entity_type == "correspondent":
            async for doc in session.documents_by_correspondent(dupe.id):
                doc.correspondent = canonical.id
                count += 1
                if execute:
                    await session.update_document(doc)
        elif entity_type == "tag":
            async for doc in session.documents_by_tag_id(dupe.id):
                doc.tags = [t for t in doc.tags if t != dupe.id]
                if canonical.id not in doc.tags:
                    doc.tags.append(canonical.id)
                count += 1
                if execute:
                    await session.update_document(doc)
        elif entity_type == "document_type":
            async for doc in session.documents_by_document_type(dupe.id):
                doc.document_type = canonical.id
                count += 1
                if execute:
                    await session.update_document(doc)

        click.echo(f"  {'Merged' if execute else 'Would merge'} {count} document(s).")

        if execute:
            if entity_type == "correspondent":
                await session.delete_correspondent(dupe.id)
            elif entity_type == "tag":
                await session.delete_tag(dupe.id)
            elif entity_type == "document_type":
                await session.delete_document_type(dupe.id)
            click.echo(f"  Deleted '{dupe.name}'.")
        else:
            click.echo(f"  Would delete '{dupe.name}' (use --execute to apply).")


@main.command("find-duplicates")
@click.pass_context
@click.option(
    "--correspondents/--no-correspondents",
    default=True,
    help="Cluster correspondents for duplicates.",
)
@click.option(
    "--tags/--no-tags",
    default=True,
    help="Cluster tags for duplicates.",
)
@click.option(
    "--document-types/--no-document-types",
    "document_types",
    default=True,
    help="Cluster document types for duplicates.",
)
@coro
async def find_duplicates(
    ctx: click.Context,
    *,
    correspondents: bool,
    tags: bool,
    document_types: bool,
) -> None:
    """Find and interactively merge potential duplicate entities.

    Uses an LLM to cluster correspondents, tags, and document types by
    semantic similarity. Within each cluster, entities whose documents were
    mostly identified deterministically (by the PDF renamer) are treated as
    canonical; those identified only by the VLM are offered as merge sources.
    """
    execute = ctx.obj.execute
    cfg = Config.from_file()

    async with PaperlessSession(cfg) as s:
        # Resolve identification tag IDs; collect all predefined tag IDs to
        # exclude them from the tag clustering (they're system tags, not user data).
        identified_tag_id: int | None = None
        vision_tag_id: int | None = None
        predefined_tag_ids: set[int] = set()

        for key, tag_name in cfg.predefined_tags.items():
            assert isinstance(tag_name, str)
            try:
                tag = await s.lookup_tag(tag_name)
                predefined_tag_ids.add(tag.id)
                if key == "identified":
                    identified_tag_id = tag.id
                elif key == "vision_identified":
                    vision_tag_id = tag.id
            except ObjectNotFound:
                pass

        if correspondents:
            all_corr = [c async for c in s.correspondents()]
            click.echo(f"Clustering {len(all_corr)} correspondents with LLM...")
            clusters = await cluster_with_llm(
                [c.name for c in all_corr], "correspondent", cfg
            )
            LOGGER.info("Found %d correspondent cluster(s).", len(clusters))
            if not clusters:
                click.echo("  No duplicate correspondents found.")
            for cluster_names in clusters:
                cluster_set = set(cluster_names)
                entities = [c for c in all_corr if c.name in cluster_set]
                if len(entities) >= 2:
                    await _process_duplicate_cluster(
                        session=s,
                        entity_type="correspondent",
                        cluster=entities,
                        identified_tag_id=identified_tag_id,
                        vision_tag_id=vision_tag_id,
                        execute=execute,
                    )

        if document_types:
            all_dt = [dt async for dt in s.document_types()]
            click.echo(f"Clustering {len(all_dt)} document types with LLM...")
            clusters = await cluster_with_llm(
                [dt.name for dt in all_dt], "document type", cfg
            )
            LOGGER.info("Found %d document type cluster(s).", len(clusters))
            if not clusters:
                click.echo("  No duplicate document types found.")
            for cluster_names in clusters:
                cluster_set = set(cluster_names)
                entities = [dt for dt in all_dt if dt.name in cluster_set]
                if len(entities) >= 2:
                    await _process_duplicate_cluster(
                        session=s,
                        entity_type="document_type",
                        cluster=entities,
                        identified_tag_id=identified_tag_id,
                        vision_tag_id=vision_tag_id,
                        execute=execute,
                    )

        if tags:
            all_tags = [t async for t in s.tags() if t.id not in predefined_tag_ids]
            click.echo(f"Clustering {len(all_tags)} tags with LLM...")
            clusters = await cluster_with_llm([t.name for t in all_tags], "tag", cfg)
            LOGGER.info("Found %d tag cluster(s).", len(clusters))
            if not clusters:
                click.echo("  No duplicate tags found.")
            for cluster_names in clusters:
                cluster_set = set(cluster_names)
                entities = [t for t in all_tags if t.name in cluster_set]
                if len(entities) >= 2:
                    await _process_duplicate_cluster(
                        session=s,
                        entity_type="tag",
                        cluster=entities,
                        identified_tag_id=identified_tag_id,
                        vision_tag_id=vision_tag_id,
                        execute=execute,
                    )

        click.echo("\nDone.")
