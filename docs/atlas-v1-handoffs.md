# apollo Atlas v1 release handoffs

Atlas audited [`34ce5cd6`](https://github.com/ryancinsight/apollo/commit/34ce5cd674de5efa35f302985f735a08b75c1edd) on 2026-12-02. Default [`34ce5cd6`](https://github.com/ryancinsight/apollo/commit/34ce5cd674de5efa35f302985f735a08b75c1edd) matched the audited gitlink. Start with **FFT 0.31.x → 0.32.x, independent transform lines** and choose exact package candidate numbers through the local release plan.

[Atlas provider and consumer contracts](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/README.md#provider-changes-and-consumer-acceptance) · [Atlas patch sprint checklist](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md) · [Full crate dependency inventory](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/dependencies.tsv)

## Dependency backlog

- Incoming gates **F01, F03, F04, F06, F08**. Inspect the actual dependency version, source and activated feature before changing a product path.
- Outgoing gates **F09**. Qualify separately the FFT, DCT/DST Core, NUFFT and SHT consumers, including native plans. Select each transform’s next unused local patch after its differential and adoption verdict.

## Release checklist

- [ ] Select the next local patch or an existing artifact for evidence-only work. Record the source, resolved crate graph and acceptance target for fFT plan/axis/stride/normalization, cached Bluestein, DCT/DST direct differentials.
- [ ] Close the required incoming gates for the selected crate and run the normal product path. Record native target/device, independent oracle and clean consumer evidence where required.
- [ ] Close the named outgoing handoffs. Record the reviewed artifact or Git revision, consumer lock, enabled feature and acceptance output. Repeat when a dependency or support claim changes.
- [ ] Close the next local minor gate with the compatible provider adoption and publish rehearsal where applicable. Record an individual row for each additional patch sprint and use the local release ledger for the package version.
- [ ] At beta freeze the supported crate, file, binding or application contracts. At RC rerun required consumer and platform paths against the exact release artifacts. Promote the stable line when its local and Atlas handoff exits pass.

## Atlas sprint checkpoints

Use these integration sprint numbers when recording cross-repo evidence. Add the actual local package version, exact revision and target in the same record. The member’s release ladder determines which local patch or minor carries each change.

| Atlas sprint | Deliverable or consumer proof |
| --- | --- |
| [v0.1.2](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v01x--establish-the-scope-exact-baseline-and-owners) | Check Atlas pin vs local release branch and record any source or manifest drift. |
| [v0.2.1](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Qualify Eunomia subnormal integer powers and scalar layout at the Rust floor (F01). |
| [v0.2.3](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Prove Themis topology fallback, affinity and deterministic failure behavior (F03). |
| [v0.2.4](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Prove Melinoe branded disjoint partitions and the declared atomic target floor (F03). |
| [v0.2.5](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Prove Mnemosyne alignment, ownership, reclamation and failure rollback under its real callers (F03). |
| [v0.2.6](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Qualify Hermes scaled CSR ISA dispatch with independent CPU reference and fallback (F03). |
| [v0.3.1](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v03x--qualify-numerical-and-scientific-provider-increments) | Prove Leto sparse storage and pivot/permutation correctness with bounded memory (F06). |
| [v0.3.3](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v03x--qualify-numerical-and-scientific-provider-increments) | Prove Hephaestus core/host queue, ownership and adapter contracts (F08). |
| [v0.3.4](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v03x--qualify-numerical-and-scientific-provider-increments) | Prove Apollo FFT, DCT/DST, NUFFT and SHT on enabled product features against references (F09). |
| [v0.4.0](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v04x--qualify-runtime-data-and-tensor-adoption) | Select the Moirai runtime/parallel/sync and host/transport cohorts (F04/F05). |
| [v0.7.1](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v07x--qualify-cross-product-interoperability-and-distribution) | Dry-run the exact publishable package closure or rebuild the declared Git source from an external checkout. |
| [v0.9.3](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v09x--prepare-stable-candidates-and-the-graph-freeze) | Compare the supported public API and file compatibility against the local release baseline. |
| [v0.9.4](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v09x--prepare-stable-candidates-and-the-graph-freeze) | Install the declared artifacts independently and retain consumer feature, version and source evidence. |

## Crates at the audited pin

| Package | Version | Publication setting | Local required dependencies |
| --- | --- | --- | --- |
| [`apollo-alloc`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-alloc/Cargo.toml) | 0.17.1 | publish=false | — |
| [`apollo-bench`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-bench/Cargo.toml) | 0.17.2 | publish=false | `apollo-alloc` |
| [`apollo-czt`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-czt/Cargo.toml) | 0.14.0 | publish permitted by manifest | `apollo-fft`, `apollo-leto-interop` |
| [`apollo-dctdst`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-dctdst/Cargo.toml) | 0.14.0 | publish permitted by manifest | `apollo-dctdst-core`, `apollo-fft`, `apollo-leto-interop` |
| [`apollo-dctdst-core`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-dctdst-core/Cargo.toml) | 0.17.2 | publish permitted by manifest | — |
| [`apollo-dht`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-dht/Cargo.toml) | 0.14.0 | publish permitted by manifest | `apollo-fft`, `apollo-leto-interop` |
| [`apollo-fft`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-fft/Cargo.toml) | 0.31.0 | publish permitted by manifest | `apollo-fft-macros`, `apollo-leto-interop` |
| [`apollo-fft-macros`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-fft-macros/Cargo.toml) | 0.3.1 | publish permitted by manifest | — |
| [`apollo-frft`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-frft/Cargo.toml) | 0.13.0 | publish permitted by manifest | `apollo-fft`, `apollo-leto-interop` |
| [`apollo-fwht`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-fwht/Cargo.toml) | 0.13.0 | publish permitted by manifest | `apollo-fft`, `apollo-leto-interop` |
| [`apollo-gft`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-gft/Cargo.toml) | 0.14.0 | publish permitted by manifest | `apollo-fft`, `apollo-leto-interop` |
| [`apollo-hilbert`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-hilbert/Cargo.toml) | 0.16.0 | publish permitted by manifest | `apollo-fft`, `apollo-leto-interop` |
| [`apollo-leto-interop`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-leto-interop/Cargo.toml) | 0.22.0 | publish permitted by manifest | — |
| [`apollo-mellin`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-mellin/Cargo.toml) | 0.15.0 | publish permitted by manifest | `apollo-fft`, `apollo-leto-interop` |
| [`apollo-ntt`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-ntt/Cargo.toml) | 0.13.0 | publish permitted by manifest | `apollo-leto-interop` |
| [`apollo-nufft`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-nufft/Cargo.toml) | 0.12.0 | publish permitted by manifest | `apollo-fft`, `apollo-leto-interop` |
| [`apollo-python`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-python/Cargo.toml) | 0.2.3 | publish=false | `apollo-dctdst`, `apollo-dctdst-core`, `apollo-dht`, `apollo-fft`, `apollo-fwht`, `apollo-nufft` |
| [`apollo-qft`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-qft/Cargo.toml) | 0.13.0 | publish permitted by manifest | `apollo-fft`, `apollo-leto-interop` |
| [`apollo-radon`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-radon/Cargo.toml) | 0.14.0 | publish permitted by manifest | `apollo-fft`, `apollo-leto-interop` |
| [`apollo-sdft`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-sdft/Cargo.toml) | 0.12.0 | publish permitted by manifest | `apollo-fft`, `apollo-leto-interop` |
| [`apollo-sft`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-sft/Cargo.toml) | 0.13.0 | publish permitted by manifest | `apollo-fft`, `apollo-leto-interop` |
| [`apollo-sht`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-sht/Cargo.toml) | 0.11.0 | publish permitted by manifest | `apollo-fft`, `apollo-leto-interop` |
| [`apollo-stft`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-stft/Cargo.toml) | 0.13.0 | publish permitted by manifest | `apollo-fft`, `apollo-leto-interop` |
| [`apollo-validation`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-validation/Cargo.toml) | 0.7.0 | publish permitted by manifest | `apollo-czt`, `apollo-dctdst`, `apollo-dht`, `apollo-fft`, `apollo-frft`, `apollo-fwht`, `apollo-gft`, `apollo-hilbert`, `apollo-mellin`, `apollo-ntt`, `apollo-nufft`, `apollo-qft`, `apollo-radon`, `apollo-sdft`, `apollo-sft`, `apollo-sht`, `apollo-stft`, `apollo-wavelet` |
| [`apollo-wavelet`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/crates/apollo-wavelet/Cargo.toml) | 0.14.0 | publish permitted by manifest | `apollo-fft`, `apollo-leto-interop` |
| [`xtask`](https://github.com/ryancinsight/apollo/blob/34ce5cd674de5efa35f302985f735a08b75c1edd/xtask/Cargo.toml) | 0.1.1 | publish=false | — |
