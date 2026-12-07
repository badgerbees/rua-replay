# Release Caduceus RUA

Caduceus distributes release assets through its own [GitHub Releases](https://github.com/badgerbees/caduceus-rua/releases). A release includes a source archive, a demo archive with the curated benchmark data, and SHA-256 checksums.

1. Confirm the [Caduceus CI](../.github/workflows/check.yml) checks passed on the intended release commit.
2. Run [Caduceus Release](../.github/workflows/publish.yml) manually to preview the artifact. The manual run builds both archives, recomputes the benchmark summary, and verifies the checksums.
3. Publish a GitHub release against a new tag on the verified commit. The workflow builds the same archives from that tag and attaches them to the release.

The workflow uses the repository’s GitHub token to attach assets. Keep the inherited SDK package names for compatibility with existing callers. Registry distribution would require separate Caduceus package identities.

Verify downloaded assets with `sha256sum -c SHA256SUMS`. The [quickstart](../README.md#quickstart) shows how to build the station and run the demos from source.
