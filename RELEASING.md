# Releasing StraTyper on PyPI

Releases are published by GitHub Actions (`.github/workflows/publish.yml`)
with PyPI trusted publishing, so no PyPI password or token is stored in the
repository.

## One-time setup

1. On [pypi.org](https://pypi.org) and [test.pypi.org](https://test.pypi.org)
   (separate accounts, both with two-factor authentication), go to
   Account settings > Publishing > "Add a new pending publisher" and enter:

   | Field | PyPI | TestPyPI |
   | --- | --- | --- |
   | PyPI project name | `stratyper` | `stratyper` |
   | Owner | `VIDA-NYU` | `VIDA-NYU` |
   | Repository name | `stratyper` | `stratyper` |
   | Workflow name | `publish.yml` | `publish.yml` |
   | Environment name | `pypi` | `testpypi` |

   The first upload creates the project. Afterwards, add another maintainer
   under the project's Collaborators settings.
2. In the GitHub repository, Settings > Environments, create the environments
   `pypi` and `testpypi`. Optionally, add yourself as a required reviewer of
   `pypi`, so a release waits for your approval before it is published.

## Each release

1. Set the new version in `src/stratyper/__init__.py` (`__version__`) and
   merge it to `main`. A version can be published only once, even if it is
   deleted afterwards.
2. Optional, to check the release first: Actions > Publish > Run workflow
   publishes to TestPyPI. Then, in a new environment:

   ```bash
   pip install --index-url https://test.pypi.org/simple/ \
       --extra-index-url https://pypi.org/simple/ stratyper
   stratyper --help
   ```

3. Create a GitHub release with the tag `v<version>` (e.g. `v0.1.0`) and
   publish it. The workflow checks that the tag matches the version, builds
   the package and publishes it to PyPI.
