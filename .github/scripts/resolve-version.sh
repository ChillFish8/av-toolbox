#!/usr/bin/env bash
# Resolves the version a release workflow builds and checks it against the workspace version.
#
# The version is the release tag on a release, or the dispatch input, or the workspace version when the input is
# empty. A mismatch fails a release or an attaching dispatch, and only warns on a dry-run dispatch.
set -euo pipefail

ATTACH="${ATTACH:-false}"
cargo_version="$(python3 -c "import tomllib, pathlib; print(tomllib.loads(pathlib.Path('Cargo.toml').read_text())['workspace']['package']['version'])")"

if [ "${EVENT_NAME}" = "release" ]; then
    # The pull command only fetches packs from tags that start with `v`.
    if [[ "${RELEASE_TAG}" != v* ]]; then
        echo "::error::release tag '${RELEASE_TAG}' must start with 'v', e.g. v${cargo_version}"
        exit 1
    fi

    version="${RELEASE_TAG}"
else
    if [ "${ATTACH}" = "true" ] && [ -z "${DISPATCH_VERSION:-}" ]; then
        echo "::error::attach needs an explicit version"
        exit 1
    fi

    version="${DISPATCH_VERSION:-${cargo_version}}"
fi

version="${version#v}"

if ! [[ "${version}" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]]; then
    echo "::error::'${version}' is not a valid semantic version (expected X.Y.Z or X.Y.Z-suffix)"
    exit 1
fi

if [ "${cargo_version}" != "${version}" ]; then
    message="version ${version} does not match Cargo.toml ${cargo_version}"

    if [ "${EVENT_NAME}" = "release" ] || [ "${ATTACH}" = "true" ]; then
        echo "::error::${message}"
        exit 1
    fi

    echo "::warning::${message}"
fi

attach_tag=""
if [ "${EVENT_NAME}" = "release" ]; then
    attach_tag="${RELEASE_TAG}"
elif [ "${ATTACH}" = "true" ]; then
    attach_tag="v${version}"

    if ! gh release view "${attach_tag}" --repo "${GITHUB_REPOSITORY}" > /dev/null; then
        echo "::error::no release exists for ${attach_tag}"
        exit 1
    fi

    git fetch --quiet origin "refs/tags/${attach_tag}:refs/tags/${attach_tag}"
    tag_sha="$(git rev-parse "${attach_tag}^{commit}")"
    if [ "${tag_sha}" != "${GITHUB_SHA}" ]; then
        echo "::warning::dispatch commit ${GITHUB_SHA} differs from ${attach_tag} (${tag_sha})"
    fi
fi

{
    echo "version=${version}"
    echo "attach_tag=${attach_tag}"
} >> "${GITHUB_OUTPUT}"
