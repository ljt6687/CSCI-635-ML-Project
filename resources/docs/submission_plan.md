# Submission cleanup plan

Requested December 2, 2026. The instructor grades repository structure and documentation and requires `code/`, `resources/`, and `data/`, together with a project README and requirements file. This plan carries out the user's request to reorganize and commit the existing work in stages.

## Layout decision

Put all implementations, scripts, notebooks and tests under `code/`. Put final presentation material, reference links, reports and project documentation under `resources/`. Keep dataset/model downloads under `data/`, with tracked instructions and small metadata but ignored image archives and weights. Retain root-level Python packaging files so installation still starts from the repository root.

Keeping the old `src/` and `scripts/` layout would leave the guideline's `code/` requirement only partially satisfied. Rewriting the experiment pipeline would broaden this submission task unnecessarily. The chosen approach is a path-preserving refactor with explicit packaging and import updates.

## Commit stages

1. Record this plan and preserve a private inventory of the existing uncommitted work.
2. Consolidate code, fix package/notebook/test paths, and run the affected tests.
3. Organize final slides, draft paper, course guidelines and existing report summaries under resources.
4. Add a curated experiment evidence bundle with source run identities and file hashes.
5. Write an examiner entry point, dataset setup instructions and reproduction guides.
6. Run submission checks, record their scope/results, and leave a clean committed checkout.

## Validation and limits

Preserve notebook outputs and archived metrics. Verify that path changes do not alter dataset identity, split membership, class mappings or evaluation rules. Test package imports, unit tests, notebook syntax (excluding Colab-only magic), report links, evidence hashes and large-file exclusions. Training and downloading the full dataset are separate from this cleanup and are not completion criteria.

The existing worktree includes earlier presentation/notebook/documentation changes from this chat. Include those in the appropriate commits, without rewriting prior author commits. The three completed comparison models are neural detectors; reorganizing the repository does not resolve the outstanding traditional-model component in the project guideline.
