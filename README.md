# PySCF Mobile for iOS (v1.0.0)

An offline, self-contained quantum chemistry app for iOS and iPadOS built on **PySCF 2.14.0**, **NumPy 2.1.3**, **Libxc**, **libcint**, and **LLVM OpenMP**, paired with a native **SwiftUI + SceneKit** front end. Cross-compiled entirely from Linux — no Mac, no Xcode, no Apple-proprietary toolchain required.

**Status: v1.0.0 Stable Release.** Verified on real iPadOS (`arm64`, iPadOS 15.5+ / iOS 15.6+) with TrollStore / sideloading, passing all 58 bundle/binary validation checks (`en` and `zh-Hans` bilingual UI, 422 localized keys).

## Key Features (v1.0.0)

### Quantum Chemistry Engine (`src/pyscf_mobile/`)
- **Electronic Structure Methods**: RHF, UHF, ROHF, RKS/UKS DFT (via Libxc — B3LYP, PBE, PBE0, M06-2X, ωB97X-D, etc.), MP2, and CCSD on standard Gaussian basis sets (STO-3G, 3-21G, 6-31G*, 6-311G**, def2-SVP, def2-TZVP, cc-pVDZ, etc.).
- **Geometry Optimization & Potential Energy Scans**: Internal-coordinate geometry optimization and 1D bond-length scans with live progress reporting.
- **Spectroscopy (¹H / ¹³C NMR & IR)**:
  - GIAO magnetic shielding and TMS-referenced ¹H / ¹³C chemical shift prediction with Weisfeiler–Lehman topological symmetry grouping and Clayden-style spectrum charts.
  - Analytical/numerical Hessian IR vibrational spectra with fast/precise grid modes, ZPE, intensity-weighted peaks, and automatic stretching/bending mode assignment (annotating multiple bonds and diagnostic heteroatom single bonds).
- **Wavefunction & Bonding Analysis**:
  - **NBO-style E(2) Donor–Acceptor Analysis**: Second-order perturbation stabilization energies on closed- and open-shell ($\alpha/\beta$) wavefunctions with automatic $\sigma/\pi/\sigma^*/\pi^*/n/\text{RY}^*$ orbital labeling.
  - **Universal Variational NRT Resonance Analysis**: Wavefunction-driven curved-arrow BFS generator on orthonormal JANPA NAOs using unified Fock $E^{(2)}$ selection, concerted cyclic Kekulé shifts, Berge augmenting-path $\pi$-matching, and an exact Fenchel-dual damped Newton simplex solver. Handles closed-shell, open-shell ($\alpha \otimes \beta$), hypervalent 3c-4e ($\text{XeF}_2$, $\text{SF}_6$), 3c-2e/3c-3e ($\text{B}_2\text{H}_6$, $\text{H}_3$), $n \to \text{empty-}p$ ($\text{BF}_3$), aromatic/push-pull systems, and single-Lewis saturated molecules seamlessly.
  - Mulliken / Löwdin / JANPA NAO population analysis, dipole moments, frontier orbital energies, and 3D volumetric grids (MOs, electron density, MEP).
- **Export & History**: Full persistent calculation history (including E(2), resonance, NMR, IR, and engine logs) and one-click **Gaussian 16 + NBO 3.1 compatible `.txt`** full report export.

### Native SwiftUI + SceneKit Interface (`ios/PySCF/`)
- **WebMO-style 3D Molecule Builder**: Periodic-table element picker, tap-to-place atoms, drag-to-bond (single/double/triple), formal charge assignment, direct bond-length / bond-angle / dihedral editing and bond rotation, plus one-tap VSEPR geometry cleanup & hydrogen saturation.
- **3D Visualization**: Interactive SceneKit viewer with Blinn-Phong lighting, translucent rainbow-LUT MEP-mapped electron density surfaces, and phase-colored molecular orbital isosurfaces.
- **2D Chemical Diagrams**: Skeletal formula rendering for organic molecules, formal charge badges, lone-pair / radical dots, collinear cumulene central carbon dots (`= • =`), resonance contribution bars, and hybrid bond-order overlays.
- **Bilingual Localization**: Complete English (`en`) and Simplified Chinese (`zh-Hans`) interface.

## Repository Layout

Everything below is additive; the upstream PySCF source tree remains intact.

| Path | Description |
|---|---|
| `ios/PySCF/` | SwiftUI app: 3D builder, results, spectroscopy, resonance diagrams, 3D orbital/density views, history, export |
| `ios/PySCF/Engine/` | `PythonBridge` — boots embedded CPython 3.13 and communicates over JSON-RPC |
| `ios/native/` | C acceleration extension for SCF hot paths |
| `src/pyscf_mobile/` | Mobile engine layer: SCF/DFT/MP2/CCSD, `geomopt.py`, `spectroscopy.py`, `ezreson.py` (NRT/JANPA), `gaussian_export.py` |
| `scripts/` | Linux-to-iOS cross-compilation pipeline, localization checks, and 58-check bundle validator |
| `tests/` | Engine, spectroscopy, resonance, and bridge contract test suites |

## Architecture

```
SwiftUI + SceneKit views
     |  AppModel
     v
PySCFEngine (Swift)
     |  JSON-RPC over stdin/stdout
     v
PythonBridge (Swift) --boots--> embedded CPython 3.13
                                    |
                                    v
                     PySCF 2.14.0 + NumPy 2.1.3 + libomp + libcint + libxc
```

`PythonBridge` runs an embedded CPython interpreter inside the app bundle and communicates over line-delimited JSON-RPC, keeping the Swift UI cleanly decoupled from the quantum chemistry engine.

## Installing the Release IPA

Download `PySCF-v1.0.0-ios-arm64.ipa` from [GitHub Releases](https://github.com/linfuhui272722/pyscf-try-to-port-to-iOS/releases):
- **TrollStore** (iOS/iPadOS 15.5–17.0): Install the `.ipa` directly.
- **Sideloading** (AltStore / SideStore / Sideloadly): Re-sign with your Apple ID and install on any `arm64` iOS/iPadOS 15.6+ device.

## Building from Source (Linux)

Requirements: a Linux host (`x86_64` or `aarch64`), `curl`, `tar`, `cmake`, a C/C++ toolchain, and ~8 GB of free disk.

```bash
scripts/setup-ios-toolchain.sh   # iPhoneOS 15.6 SDK + Darwin cross-toolchain
scripts/fetch-swift-ios.sh       # Swift 5.6 for Linux (provides ld64.lld)
scripts/build-numpy-ios.sh       # NumPy 2.1.3 for arm64 iOS
scripts/build-libomp-ios.sh      # OpenMP runtime (libomp) for arm64 iOS
scripts/build-pyscf-ios.sh       # PySCF + libcint + libxc + native ext
scripts/build-ios-app.sh         # assemble and ad-hoc sign PySCF.app
scripts/validate-ios-app.sh      # verify 58/58 bundle, ABI & localization checks
```

Each step is incremental and skips completed work. Pinned toolchain artefacts:

| Artefact | Source | Version |
|---|---|---|
| iPhoneOS15.6.sdk | `theos/sdks` | `master-146e41f` |
| Darwin toolchain | `L1ghtmann/llvm-project` | `test-210562a` |
| Swift 5.6 | `download.swift.org` | `swift-5.6-RELEASE` |
| libomp | `llvm/llvm-project` | `llvmorg-11.1.0` |

## Limitations & Scope

- **Main-group & small-to-medium molecules**: Best suited for gas-phase ground-state organic and main-group inorganic systems on modest basis sets; large molecules, transition-metal $d$-orbital NRT, implicit solvation (PCM/SMD), TD-DFT excited states, and TS/IRC searches are outside v1.0.0 scope.
- **Signing**: Release `.ipa` binaries are ad-hoc signed for TrollStore / developer re-signing (not App Store signed).
- **Architecture**: `arm64` iOS/iPadOS devices only (no simulator slice).

## Reporting Issues

This repository maintains the iOS port. Upstream PySCF bugs belong at [pyscf/pyscf](https://github.com/pyscf/pyscf/issues); issues with the iOS app or mobile engine are welcome here.

---

<div align="left">
  <img src="https://github.com/pyscf/pyscf-doc/blob/master/logo/pyscf-logo.png" height="80px"/>
</div>

Python-based Simulations of Chemistry Framework
-----------------------------------------------
[![Build Status](https://github.com/pyscf/pyscf/workflows/CI/badge.svg)](https://github.com/pyscf/pyscf/actions?query=workflow%3ACI)
[![codecov](https://codecov.io/gh/pyscf/pyscf/branch/master/graph/badge.svg)](https://codecov.io/gh/pyscf/pyscf)

2026-07-17

* [Stable release 2.14.0](https://github.com/pyscf/pyscf/releases/tag/v2.14.0)
* [Changelog](../master/CHANGELOG)
* [Documentation](http://www.pyscf.org)
* [Installation](#installation)
* [Features](../master/FEATURES)
* [News](https://pyscf.org/news.html): **3rd PySCF Developers Meeting!**


# Installation

* Install stable release:

        pip install pyscf

* New features developed in recent years are available in the pyscf-forge package:

        pip install pyscf-forge

* Certain modules are maintained as extensions of PySCF, such as dispersion,
  dmrgscf, fciqmc, icmpspt, properties, semiempirical, shciscf ... (more on
  https://github.com/pyscf) can be installed using pip:

        pip install pyscf[all]

  An individual extension can be installed:

        pip install pyscf[dispersion]

* More details of custom installation can be found in
  [installation manual](http://pyscf.org/user/install.html#build-from-source)


# Citing PySCF

## Base PySCF
The following paper should be cited in publications utilizing the PySCF program package:

[The Python simulations of chemistry framework: 10 years of an open-source quantum chemistry project](https://doi.org/10.1063/5.0337441),
Qiming Sun, Matthew R Hermes, Xiaojie Wu, Huanchen Zhai, Xing Zhang, Abdelrahman M. Ahmed, Juan José Aucar, Oliver J. Backhouse, Samragni Banerjee, Peng Bao, Nikolay A. Bogdanov, Kyle Bystrom, Frédéric Chapoton, Ning-Yuan Chen, Ivan Yu. Chernyshov, Helen S. Clifford, Sander Cohen-Janes, Zhi-Hao Cui, Yann D. Damour, Nike Dattani, Linus Bjarne Dittmer, Sebastian Ehlert, Janus Juul Eriksen, Francesco A. Evangelista, Simon A. Ewing, Ardavan Farahvash, Kevin Focke, Yang Gao, Kevin E. Gasperich, Nathan Gillispie, Jonas Greiner, Matthew R. Hennefarth, Jan Hermann, Christopher Hillenbrand, Joonatan Huhtasalo, Basil Ibrahim, Bhavnesh Jangid, Alireza Nejati Javaremi, Andrew J. Jenkins, Yu Jin, Daniel S. King, Derk Pieter Kooi, Jo S. Kurian, Henrik R. Larsson, Bryan Tak Gwong Lau, Seunghoon Lee, Susi Lehtola, Chenghan Li, Hao Li, Jiachen Li, Rui Li, Shuhang Li, Aleksandr O. Lykhin, Ankit Mahajan, Nastasia Mauger, Pablo del Mazo-Sevillano, Jonathan Moussa, Kousuke Nakano, Verena A. Neufeld, Linqing Peng, Hung Q. Pham, Peter Pinski, Pavel Pokhilko, Zhichen Pu, Yubing Qian, Stephen Jon Quiton, Wanja T. Schulze, Thais R. Scott, Aniruddha Seal, James D. Serna, James E. T. Smith, Kori E. Smyser, Terrence Stahl, Chong Sun, Kevin J. Sung, Egor Trushin, Shiv Upadhyay, Ethan A. Vo, Thijs Vogels, Shirong Wang, Tai Wang, Xiao Wang, Xubo Wang, Yuanheng Wang, Mark Williamson, Junjie Yang, Hong-Zhou Ye, Chia-Nan Yeh, Haiyang Yu, Jincheng Yu, Victor Wen-zhe Yu, Chaoqun Zhang, Dayou Zhang, Yichi Zhang, Zijun Zhao, Zehao Zhou, Andrew J. Zhu, Tianyu Zhu, Timothy C. Berkelbach, Laura Gagliardi , Sandeep Sharma, Alexander Sokolov, Garnet Kin-Lic Chan,
*J. Chem. Phys.*, **165**, 102502 (2026). doi:[10.1063/5.0337441](https://doi.org/10.1063/5.0337441)

## Density functional calculations

As PySCF does not implement density functionals, instead employing external libraries to handle their evaluation, these libraries should also be cited in publications employing PySCF for density functional calculations.

If your calculation employed Libxc, cite

[Recent developments in libxc — A comprehensive library of functionals for density functional theory](https://doi.org/10.1016/j.softx.2017.11.002),
Susi Lehtola, Conrad Steigemann, Micael J.T. Oliveira, and Miguel A.L. Marques,
*SoftwareX* **7**, 1 (2018). doi:[10.1016/j.softx.2017.11.002](https://doi.org/10.1016/j.softx.2017.11.002)

If your calculation employed XCFun, cite

[Arbitrary-order density functional response theory from automatic differentiation](https://doi.org/10.1021/ct100117s),
Ulf Ekström, Lucas Visscher, Radovan Bast, Andreas J. Thorvaldsen, and Kenneth Ruud,
*J. Chem. Theory Comput.* **6**, 1971 (2010). doi:[10.1021/ct100117s](https://doi.org/10.1021/ct100117s)

# Bug reports and feature requests

Please submit tickets on the [issues](https://github.com/pyscf/pyscf/issues) page.
