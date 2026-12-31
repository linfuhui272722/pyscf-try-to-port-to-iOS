// AppModel.swift
//
// Observable application state.  Owns the engine client and publishes the
// results the SwiftUI views render.  All mutations happen on the main actor;
// the expensive engine calls are awaited off the main thread.

import Foundation
import SwiftUI

/// Which calculation the run button should perform.
enum CalculationKind: String, CaseIterable, Identifiable {
    case scf = "SCF"
    case dft = "DFT"
    case optimise = "OPT"
    case mp2 = "MP2"
    case ccsd = "CCSD"

    var id: String { rawValue }

    /// Geometry relaxation runs on a Kohn-Sham reference, so it needs the
    /// functional picker that DFT uses.
    var usesFunctional: Bool { self == .dft || self == .optimise }

    /// Periodic boundary conditions are supported for SCF, DFT, and fixed-cell OPT.
    var supportsPeriodic: Bool { self == .scf || self == .dft || self == .optimise }

    var blurb: String {
        switch self {
        case .scf: return L("calc.scf.blurb")
        case .dft: return L("calc.dft.blurb")
        case .optimise: return L("calc.optimise.blurb")
        case .mp2: return L("calc.mp2.blurb")
        case .ccsd: return L("calc.ccsd.blurb")
        }
    }
}

/// How hard the geometry relaxation works per step.
///
/// The XC quadrature dominates the cost of a Kohn-Sham relaxation, and a coarse
/// grid moves the nuclei to the same place for a fraction of the time. The
/// engine always re-evaluates the final structure on the production grid, so
/// these settings trade only relaxation time against how tightly the surface is
/// followed, never the accuracy of the reported energy.
enum RelaxationAccuracy: String, CaseIterable, Identifiable {
    case fast
    case balanced
    case precise

    var id: String { rawValue }

    /// Grid used while the nuclei move. `nil` lets the engine pick.
    var relaxGridLevel: Int? {
        switch self {
        case .fast: return 0
        case .balanced: return nil
        case .precise: return nil
        }
    }

    /// Grid used for the reported single point. `nil` keeps the PySCF default.
    var gridLevel: Int? {
        switch self {
        case .fast, .balanced: return nil
        case .precise: return 4
        }
    }

    /// Set on the precise setting, where the relaxation must not use the cheap
    /// grid at all.
    var forcesProductionGrid: Bool { self == .precise }

    var blurb: String {
        switch self {
        case .fast: return L("accuracy.fast.blurb")
        case .balanced: return L("accuracy.balanced.blurb")
        case .precise: return L("accuracy.precise.blurb")
        }
    }

    var label: String {
        switch self {
        case .fast: return L("accuracy.fast")
        case .balanced: return L("accuracy.balanced")
        case .precise: return L("accuracy.precise")
        }
    }
}

/// Whether a geometry relaxation approximates its two-electron integrals.
///
/// Density fitting replaces the four-centre integrals a relaxation is built from
/// with three-centre ones against an auxiliary basis, which is a large win once
/// the basis is big enough to make those integrals the bottleneck and a loss
/// below that, where the auxiliary-basis setup is not repaid. The crossover
/// depends on the molecule and the device, so the engine's automatic choice is
/// offered as one option rather than being the only one.
enum DensityFitChoice: String, CaseIterable, Identifiable {
    case automatic
    case on
    case off

    var id: String { rawValue }

    /// Passed to the engine as `densityFit`; `nil` means "decide from the basis
    /// size", which is what the engine does when the key is absent.
    var requested: Bool? {
        switch self {
        case .automatic: return nil
        case .on: return true
        case .off: return false
        }
    }

    var label: String {
        switch self {
        case .automatic: return L("densityFit.automatic")
        case .on: return L("densityFit.on")
        case .off: return L("densityFit.off")
        }
    }

    var blurb: String {
        switch self {
        case .automatic: return L("densityFit.automatic.blurb")
        case .on: return L("densityFit.on.blurb")
        case .off: return L("densityFit.off.blurb")
        }
    }
}

/// Built-in periodic cell presets with Cartesian coordinates in Ångström.
struct PeriodicPreset: Identifiable, Hashable {
    let id: String
    let titleKey: String
    let formula: String
    let atoms: String
    let lattice: String
    let dimension: Int
    let kmesh: [Int]

    static let all: [PeriodicPreset] = [
        PeriodicPreset(
            id: "h2_box",
            titleKey: "builder.periodic.preset.h2",
            formula: "H₂ (3D)",
            atoms: "H 0 0 0; H 0 0 0.74",
            lattice: "4.0 0 0\n0 4.0 0\n0 0 4.0",
            dimension: 3,
            kmesh: [1, 1, 1]
        ),
        PeriodicPreset(
            id: "si_diamond",
            titleKey: "builder.periodic.preset.si",
            formula: "Si₂ (3D)",
            atoms: "Si 0 0 0; Si 1.3575 1.3575 1.3575",
            lattice: "0 2.715 2.715\n2.715 0 2.715\n2.715 2.715 0",
            dimension: 3,
            kmesh: [1, 1, 1]
        ),
        PeriodicPreset(
            id: "graphene_slab",
            titleKey: "builder.periodic.preset.graphene",
            formula: "C₂ (2D)",
            atoms: "C 0 0 0; C 1.2339 0.7124 0",
            lattice: "2.4678 0 0\n-1.2339 2.1372 0\n0 0 10.0",
            dimension: 2,
            kmesh: [1, 1, 1]
        ),
    ]
}

/// Navigation destinations for the iPad/iPhone split view.
enum Screen: String, CaseIterable, Identifiable {
    case builder = "Builder"
    case results = "Results"
    case history = "History"
    case orbitals = "Orbitals"
    case density = "Density"
    case table = "Elements"
    case diagnostics = "Diagnostics"

    var id: String { rawValue }

    /// Localised sidebar and navigation title.
    var title: String { L("screen.\(rawValue.lowercased())") }

    var systemImage: String {
        switch self {
        case .builder: return "atom"
        case .results: return "chart.bar.doc.horizontal"
        case .history: return "clock.arrow.circlepath"
        case .orbitals: return "waveform.path.ecg"
        case .density: return "square.grid.3x3"
        case .table: return "tablecells"
        case .diagnostics: return "stethoscope"
        }
    }
}

@MainActor
final class AppModel: ObservableObject {

    // MARK: - Published state

    @Published var screen: Screen = .builder

    @Published var atomSpec: String = "O 0 0 0; H 0 0 0.9584; H 0 0.9267 -0.2421"
    let editor = MoleculeEditorState()
    @Published var calculation: CalculationKind = .scf
    @Published var basis: String = "sto-3g"
    @Published var periodicBasis: String = "gth-szv"
    @Published var functional: String = "b3lyp"
    @Published var charge: Int = 0
    @Published var spin: Int = 0
    @Published var solvent: SolventChoice = .gas
    @Published var customSolventEps: Double = 4.0

    var activeSolventKey: String? {
        guard !isPeriodic, solvent != .gas else { return nil }
        return solvent.rawValue
    }

    var activeSolventEps: Double? {
        guard !isPeriodic, solvent != .gas else { return nil }
        if solvent == .custom {
            return max(1.05, customSolventEps)
        }
        return solvent.defaultEps
    }

    // MARK: - Periodic boundary conditions

    @Published var isPeriodic: Bool = false
    /// 3 for a bulk crystal, 2 for a slab with a vacuum vector along c.
    @Published var periodicDimension: Int = 3
    /// Three lattice vectors (one row per vector), in Ångström.
    @Published var latticeSpec: String = "4.0 0 0\n0 4.0 0\n0 0 4.0"
    @Published var kmeshA: Int = 1
    @Published var kmeshB: Int = 1
    @Published var kmeshC: Int = 1

    /// Basis sets available for the active mode (molecular vs periodic GTH).
    var activeBasisSets: [String] {
        if isPeriodic {
            let periodic = capabilities?.periodicBasisSets ?? []
            return periodic.isEmpty ? ["gth-szv", "gth-dzvp", "gth-tzvp"] : periodic
        }
        let molecular = capabilities?.basisSets ?? []
        return molecular.isEmpty ? [basis] : molecular
    }

    /// The basis set sent to the engine for the current mode.
    var activeBasis: String {
        isPeriodic ? periodicBasis : basis
    }

    /// Monkhorst-Pack mesh for the active periodic dimension (k_c = 1 for 2D slabs).
    var activeKmesh: [Int] {
        periodicDimension == 2 ? [kmeshA, kmeshB, 1] : [kmeshA, kmeshB, kmeshC]
    }

    /// Parses ``latticeSpec`` into three 3-vectors, or nil if malformed.
    var parsedLattice: [[Double]]? {
        let rows = latticeSpec
            .components(separatedBy: CharacterSet(charactersIn: "\n;"))
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard rows.count == 3 else { return nil }
        var vectors: [[Double]] = []
        vectors.reserveCapacity(3)
        for row in rows {
            let tokens = row
                .replacingOccurrences(of: ",", with: " ")
                .split(whereSeparator: { $0.isWhitespace })
            guard tokens.count == 3 else { return nil }
            let numbers = tokens.compactMap { Double($0) }
            guard numbers.count == 3, numbers.allSatisfy({ $0.isFinite }) else { return nil }
            vectors.append(numbers)
        }
        return vectors
    }

    /// Explains why the current lattice vectors cannot be sent to PySCF, or nil when valid.
    var latticeProblem: String? {
        guard isPeriodic else { return nil }
        guard let vectors = parsedLattice else {
            return L("builder.periodic.error.format")
        }
        for v in vectors {
            let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).squareRoot()
            if norm < 1e-6 {
                return L("builder.periodic.error.zeroVector")
            }
        }
        let a = vectors[0], b = vectors[1], c = vectors[2]
        let det = a[0] * (b[1] * c[2] - b[2] * c[1])
                - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0])
        if abs(det) < 1e-6 {
            return L("builder.periodic.error.singular")
        }
        return nil
    }
    @Published var wantGrid: Bool = true
    /// Requests the intrinsic localisation (Pipek-Mezey by default).
    @Published var wantLocalization: Bool = false
    /// The orbital the viewer is drawing, or nil for none yet.
    @Published var viewedOrbital: Int?
    /// What ``viewedOrbital`` indexes: ``"mo"`` for a canonical molecular
    /// orbital, or an intrinsic localisation method for a localised one.
    @Published var orbitalSource: String = "mo"
    /// The isosurface for ``viewedOrbital``, once fetched.
    @Published var orbitalSurface: OrbitalSurface?
    /// The amplitude the envelope is drawn at, as a fraction of the orbital's
    /// peak.  The familiar pictures use something near a twentieth.
    @Published var isovalueFraction: Double = 0.05
    /// Whether the envelope is drawn, so the molecule can be inspected alone.
    @Published var showsOrbital: Bool = true
    /// Whether the orbital list offers every orbital or only the valence ones.
    ///
    /// "Valence" means the orbitals built from the outermost occupied atomic
    /// shells, which for water is the oxygen 2s and 2p and the hydrogen 1s, and
    /// not the oxygen 1s.  The classification is the engine's, which has the
    /// coefficients; the option only decides which of the classified indices
    /// are offered.  Default off, so a run shows the ladder it always did.
    @Published var showsValenceOnly: Bool = false
    /// The orbital a tap has asked for but that has not arrived yet.
    ///
    /// Separate from ``viewedOrbital`` because that is set only once the
    /// surface is in hand, and a localised orbital takes a full mean-field
    /// solve to produce.  Without this the tapped button would look untouched
    /// for the whole of that wait, which reads as a dead control rather than as
    /// a slow one.
    @Published var pendingOrbital: Int?
    /// What ``pendingOrbital`` indexes, so a highlight is not shown on a button
    /// of a different source that happens to share the index.
    @Published var pendingOrbitalSource: String?
    /// How opaque the envelope is drawn, 0.05 to 1.  A render property only:
    /// it is applied to the existing material rather than refetching the
    /// surface, so dragging the slider does not recompute anything.
    @Published var orbitalOpacity: Double = MoleculeLayout.defaultOrbitalOpacity
    /// Set while the orbital isosurface is being computed.
    @Published var isLoadingOrbital: Bool = false
    /// Identifies the newest orbital request, so a slow earlier one cannot
    /// overwrite the answer the user is waiting for.
    private var orbitalRequestToken = 0
    /// Identifies the newest pending isovalue redraw, so a drag issues one.
    private var orbitalRedrawToken = 0

    /// The electron density as one surface coloured by atom, once fetched for
    /// the 3D view.
    @Published var densitySurface: DensitySurface?
    /// The absolute density contour the surface is drawn at, in electrons per
    /// cubic Bohr.  A lower value wraps the molecule loosely; a higher one
    /// tightens onto the atoms.
    @Published var densityLevel: Double = AppModel.defaultDensityLevel
    /// How opaque the density surface is drawn.
    @Published var densityOpacity: Double = MoleculeLayout.defaultDensityOpacity
    /// Whether the density cloud is drawn, so the molecule can be inspected
    /// alone.  The orbital viewer has the same switch for the same reason.
    @Published var showsDensity: Bool = true
    /// Set while the density surface is being computed.
    @Published var isLoadingDensity: Bool = false
    /// Identifies the newest density request, so a slow earlier one cannot
    /// overwrite the answer the user is waiting for.
    private var densityRequestToken = 0
    /// Identifies the newest pending detail-level redraw, so dragging the
    /// control issues one request rather than one per step.
    private var densityRedrawToken = 0

    /// The orbital view last written to the history, as ``source|index``.
    ///
    /// The isovalue slider refetches the same orbital on every step, and each
    /// fetch would otherwise append an entry; this is what keeps one entry per
    /// orbital rather than one per slider step.
    private var lastRecordedOrbitalView: String?
    /// The density view last written, as its contour.
    private var lastRecordedDensityView: String?

    /// The density contour offered by the detail control, loosest first.
    ///
    /// The lowest value wraps the whole molecule in one closed surface, which is
    /// the picture the screen is for.  The higher ones tighten the surface onto
    /// the atoms and eventually break it into one lobe per atom -- a different
    /// picture, offered because it is the one that shows the atoms' own density
    /// most clearly, but not the default.
    static let densityLevelChoices: [(label: String, level: Double)] = [
        ("density.detail.low", 0.002),
        ("density.detail.medium", 0.01),
        ("density.detail.high", 0.05),
    ]

    /// The default contour, matching the engine's own default.
    static let defaultDensityLevel: Double = densityLevelChoices[0].level

    /// Which detail choice ``densityLevel`` currently matches, if any.
    var densityDetailIndex: Int {
        AppModel.densityLevelChoices.firstIndex { $0.level == densityLevel } ?? 0
    }

    @Published var scanI: Int = 0
    @Published var scanJ: Int = 1
    @Published var maxOptimisationSteps: Int = 40
    @Published var relaxationAccuracy: RelaxationAccuracy = .balanced
    @Published var densityFit: DensityFitChoice = .automatic

    /// OpenMP thread count, or nil for "let the runtime decide". Mirrored into
    /// UserDefaults so the choice survives a relaunch: it is a preference about
    /// the device, not about one calculation.
    @Published var threadOverride: Int? {
        didSet {
            guard !isRestoringThreads else { return }
            let defaults = UserDefaults.standard
            if let value = threadOverride {
                defaults.set(value, forKey: Self.threadsKey)
            } else {
                defaults.removeObject(forKey: Self.threadsKey)
            }
        }
    }

    private static let threadsKey = "pyscf.threads.override"
    private var isRestoringThreads = false

    @Published var capabilities: Capabilities?
    @Published var catalog = PresetCatalog(JSONObject([:]))
    @Published var elements: [Element] = []
    @Published var geometry: GeometryDescription?
    @Published var result: ScfResult?
    @Published var scan: BondScanResult?
    @Published var optimisation: OptimisationResult?

    /// The E(2) analysis of the last run, once the user asks for it.
    ///
    /// Not fetched with the run itself: it re-runs the SCF on the localised
    /// orbitals, so it is a second calculation's worth of work and is only worth
    /// paying for when the panel is opened.
    @Published var perturbation: PerturbationResult?
    @Published var isLoadingPerturbation = false

    /// Which Lewis orbital set the E(2) analysis is built on.
    @Published var perturbationKind: String = "clpo"
    /// Identifies the newest E(2) request so rapid CLPO/LPO switches cannot race.
    private var perturbationRequestToken = 0

    /// EzReson WFRT resonance analysis of the last closed-shell run.
    @Published var resonance: ResonanceResult?
    @Published var isLoadingResonance = false
    @Published var resonanceMode: String = "auto"
    @Published var resonanceWeightScheme: String = "p2wso"
    private var resonanceRequestToken = 0

    /// Harmonic IR vibrational spectroscopy result for the last run.
    @Published var irResult: IRResult?
    @Published var isLoadingIR = false
    @Published var irQuality: IRQuality = .fast
    @Published var irProgress: IRProgressState?
    @Published var irElapsedSeconds: Double = 0
    private var irRequestToken = 0

    /// GIAO 1H / 13C NMR spectroscopy result for the last closed-shell run.
    @Published var nmrResult: NMRResult?
    @Published var isLoadingNMR = false
    private var nmrRequestToken = 0

    @Published var isBusy = false
    @Published var busyLabel = ""
    @Published var errorMessage: String?
    @Published var logText = ""
    @Published var diagnostics: String = ""
    @Published var logLocations: [String] = []
    @Published var deviceLog: String = ""
    @Published var openmpReport: String = ""

    private let engine = PySCFEngine()
    private var didBootstrap = false

    // MARK: - History

    /// Saved calculations, newest first.
    @Published var history: [HistoryEntry] = []

    /// The store behind ``history``.
    ///
    /// Lazy so the Documents directory is only touched when history is first
    /// read or written, and not during the interpreter's boot.
    private lazy var historyStore = HistoryStore.applicationStore()

    /// Reads the saved calculations from disk.
    ///
    /// Called once at bootstrap and after every mutation, rather than kept in
    /// sync incrementally: the store is the source of truth, and a list that
    /// drifts from it would show entries that are not there.
    func refreshHistory() {
        history = historyStore.load()
    }

    /// Deletes one saved calculation.
    func deleteHistory(_ entry: HistoryEntry) {
        historyStore.remove(entry.id)
        history = historyStore.load()
        log("deleted history entry \(entry.kind.rawValue)/\(entry.basis)")
    }

    /// Deletes every saved calculation.
    func deleteAllHistory() {
        historyStore.removeAll()
        history = []
        log("deleted all history")
    }

    /// The history grouped by molecule, newest group first.
    ///
    /// Computed rather than stored: it is derived entirely from ``history``, and
    /// a second stored copy could drift from it.
    var historyGroups: [HistoryGroup] { HistoryGrouping.groups(history) }

    /// The text export of one entry.
    func historyText(for entry: HistoryEntry) -> String {
        HistoryReport.text(for: entry)
    }

    /// The text export of the whole history, newest first.
    func historyText() -> String {
        HistoryReport.text(for: history)
    }

    /// Gaussian-compatible `.txt` export for the current live Results screen,
    /// bundling SCF/DFT, geometry optimisation, bond scan, E(2), EzReson, IR,
    /// and GIAO NMR whenever present.
    func currentGaussianReport() -> (text: String, fileName: String)? {
        guard result != nil || optimisation != nil else { return nil }
        let bundle = GaussianReport.Bundle(
            atomsSpec: atomSpec,
            charge: charge,
            spin: spin,
            basis: basis,
            functional: (calculation == .dft || calculation == .optimise) ? functional : nil,
            date: Date(),
            scf: result,
            optimisation: optimisation,
            scan: scan,
            perturbation: perturbation,
            resonance: resonance,
            ir: irResult,
            nmr: nmrResult
        )
        let formula = AtomSpec.formula(atomSpec)
        let methodTag = result?.method.split(separator: "/").first.map(String.init)
            ?? optimisation?.method.split(separator: "/").first.map(String.init)
            ?? "SCF"
        let name = GaussianReport.fileName(formula: formula, method: methodTag, basis: basis)
        return (GaussianReport.text(for: bundle), name)
    }

    /// Gaussian-compatible `.txt` export for one saved history entry,
    /// automatically bundling linked follow-up analyses for the same molecule.
    func gaussianReport(for entry: HistoryEntry) -> (text: String, fileName: String) {
        let text = GaussianReport.text(for: entry, allHistory: history)
        let methodTag = (entry.functional?.isEmpty == false)
            ? (entry.functional ?? entry.method)
            : entry.method
        let name = GaussianReport.fileName(
            formula: entry.formula,
            method: methodTag,
            basis: entry.basis,
            date: entry.date
        )
        return (text, name)
    }

    /// Records the result of a completed run.
    ///
    /// Called from the run path after the result is published, so a run that
    /// fails records nothing.
    private func recordHistory(kind: HistoryKind,
                               method: String,
                               basis: String,
                               functional: String?,
                               atoms: String,
                               charge: Int,
                               spin: Int,
                               energy: Double,
                               converged: Bool,
                               wallTimeMs: Double,
                               summary: String,
                               payload: JSONObject) {
        let entry = HistoryEntry(
            kind: kind,
            method: method,
            basis: basis,
            functional: functional,
            atoms: atoms,
            charge: charge,
            spin: spin,
            energy: energy,
            converged: converged,
            wallTimeMs: wallTimeMs,
            summary: summary,
            payload: HistoryStore.stripped(payload))
        history = historyStore.add(entry)
    }

    /// The history kind matching a picker selection.
    ///
    /// Separate from ``CalculationKind`` because the two serve different
    /// lifetimes: this one also names scans, and an old entry must keep
    /// decoding after a case is removed from the picker.
    private func historyKind(for calculation: CalculationKind) -> HistoryKind {
        switch calculation {
        case .scf: return .scf
        case .dft: return .dft
        case .optimise: return .optimise
        case .mp2: return .mp2
        case .ccsd: return .ccsd
        }
    }

    // MARK: - Recording views

    /// Records that an orbital surface was drawn.
    ///
    /// The mesh is deliberately not stored.  An orbital surface is up to about
    /// a megabyte of vertices, and the history cap is a hundred entries, so
    /// keeping them would put tens of megabytes in the app's Documents
    /// directory for pictures that are cheap to rebuild.  What is stored is the
    /// recipe -- which orbital, from which source, at what isovalue, on which
    /// molecule and method -- and the detail view replays it through the engine.
    ///
    /// Called once a surface has actually arrived, so a request that failed
    /// records nothing.
    func recordOrbitalView(_ surface: OrbitalSurface) {
        recordHistory(kind: .orbitals,
                      method: surface.label,
                      basis: basis,
                      functional: calculation.usesFunctional ? functional : nil,
                      atoms: atomSpec,
                      charge: charge,
                      spin: spin,
                      energy: surface.orbitalEnergy,
                      converged: true,
                      wallTimeMs: surface.wallTimeMs,
                      summary: LF("history.summary.orbital",
                                  surface.source, String(format: "%.4f", surface.isovalue)),
                      payload: OrbitalViewRecord(surface: surface,
                                                 method: referenceMethodLabel).encoded())
    }

    /// Records that a density surface was drawn.
    ///
    /// Stored as the recipe too: the contour, the method and the molecule.  The
    /// mesh is several megabytes and is rebuilt when the entry is opened.
    func recordDensityView(_ surface: DensitySurface) {
        recordHistory(kind: .density,
                      method: surface.method,
                      basis: basis,
                      functional: calculation.usesFunctional ? functional : nil,
                      atoms: atomSpec,
                      charge: charge,
                      spin: spin,
                      energy: surface.energy,
                      converged: true,
                      wallTimeMs: surface.wallTimeMs,
                      summary: LF("history.summary.density", surface.atoms.count),
                      payload: DensityViewRecord(surface: surface,
                                                 method: referenceMethodLabel).encoded())
    }

    /// The mean-field label the current builder settings would run, so a
    /// replayed view asks the engine for the same reference the live one used.
    var referenceMethodLabel: String {
        calculation.usesFunctional
            ? (spin > 0 ? "UKS" : "RKS")
            : (spin > 0 ? "ROHF" : "RHF")
    }

    // MARK: - Charge and spin

    /// Electrons the current molecule would have, or nil while the geometry has
    /// not parsed yet.
    var electronCount: Int? {
        guard let geometry = geometry, !geometry.atoms.isEmpty else { return nil }
        let bySymbol = Dictionary(uniqueKeysWithValues: elements.map { ($0.symbol, $0.z) })
        var total = 0
        for atom in geometry.atoms {
            guard let z = bySymbol[atom.element] else { return nil }
            total += z
        }
        return total - charge
    }

    /// Why the current charge and spin cannot be used together, or nil if they
    /// are fine.
    ///
    /// The engine rejects the same combinations, but it only gets a chance once
    /// the user presses Compute. Checking here lets the reason appear under the
    /// controls that cause it, before the run is attempted. PySCF's own message
    /// names neither number, which is what makes the pair hard to fix blind.
    var chargeSpinProblem: String? {
        guard let electrons = electronCount else { return nil }
        if electrons < 0 {
            return LF("builder.chargeSpin.tooMany", charge)
        }
        if (electrons - spin) % 2 != 0 {
            // 2S = N_alpha - N_beta and N_alpha + N_beta = N, so N and 2S share
            // a parity: the allowed spin values are the ones matching N.
            // Mirrors the engine's suggestion, stepping down where possible so
            // the value stays inside the stepper's range.
            let suggestion = spin - 1 >= 0 ? spin - 1 : spin + 1
            return LF("builder.chargeSpin.parity", electrons, spin, suggestion)
        }
        if spin > electrons {
            return LF("builder.chargeSpin.tooMuchSpin", spin, electrons)
        }
        return nil
    }

    // MARK: - Bootstrap

    /// Boots Python and loads the static tables.  Safe to call repeatedly.
    func bootstrap() async {
        guard !didBootstrap else { return }
        didBootstrap = true
        DiagnosticsLog.shared.write("app launch, log destinations: "
            + "\(DiagnosticsLog.shared.writableDestinations())", tag: "app")
        // Loaded before the engine, which can take seconds to boot: history is
        // on disk and has no reason to wait for the interpreter.
        refreshHistory()
        log("history: \(history.count) saved calculation(s)")
        do {
            let caps = try await engine.capabilities()
            capabilities = caps
            log("engine ready — PySCF \(caps.engine.version), NumPy \(caps.engine.numpyVersion)")
            if !caps.engine.available {
                // The engine answered but its native stack is missing. Record the
                // reason: this is the only view of the failure on a device.
                let reason = caps.engine.error ?? "no reason reported"
                log("engine unavailable — \(reason)")
                DiagnosticsLog.shared.write("engine unavailable — \(reason)", tag: "engine")
                await captureDiagnostics()
            }
            if !caps.basisSets.isEmpty {
                basis = caps.basisSets.contains("sto-3g") ? "sto-3g" : caps.basisSets[0]
            }
            if !caps.periodicBasisSets.isEmpty {
                periodicBasis = caps.periodicBasisSets.contains("gth-szv")
                    ? "gth-szv" : caps.periodicBasisSets[0]
            }
            if !caps.functionals.isEmpty {
                functional = caps.functionals.contains("b3lyp") ? "b3lyp" : caps.functionals[0]
            }
            catalog = try await engine.presets()
            elements = try await engine.elements()
            editor.syncFromExternal(atomSpec: atomSpec, elements: elements)
            await refreshGeometry()
            await restoreThreadPreference()
        } catch {
            report(error)
            await captureDiagnostics()
        }
        logLocations = DiagnosticsLog.shared.writableDestinations()
    }

    /// Dumps the interpreter report to the log file.
    ///
    /// Called whenever the engine looks unhealthy, so the on-device log carries
    /// the interpreter state rather than only the failure.
    func captureDiagnostics() async {
        do {
            let report = try await engine.diagnostics()
            let text = report.prettyPrinted()
            diagnostics = text
            DiagnosticsLog.shared.writeBlock(text, tag: "diagnostics")
        } catch {
            diagnostics = "could not collect diagnostics: "
                + ((error as? LocalizedError)?.errorDescription ?? error.localizedDescription)
            DiagnosticsLog.shared.write(diagnostics, tag: "diagnostics")
        }
    }

    // MARK: - Actions

    /// Reloads the on-device log into the UI.
    ///
    /// The log is written as the calculation runs, so this is how the run that
    /// crashed is inspected afterwards: relaunch, open Diagnostics, and the
    /// final lines name the step that was in progress.
    func refreshDeviceLog() {
        deviceLog = DiagnosticsLog.shared.tail()
    }

    /// Runs the OpenMP canary.
    ///
    /// Worth doing before a geometry optimisation, because it is the difference
    /// between "the runtime is loaded" and "the runtime can run a parallel
    /// region". The reported thread count cannot tell those apart.
    func probeOpenMP() async {
        do {
            let report = try await engine.openmp()
            openmpReport = report.prettyPrinted()
            DiagnosticsLog.shared.writeBlock(openmpReport, tag: "openmp")
        } catch {
            openmpReport = "probe failed: "
                + ((error as? LocalizedError)?.errorDescription ?? error.localizedDescription)
            DiagnosticsLog.shared.write(openmpReport, tag: "openmp")
        }
        refreshDeviceLog()
    }

    func clearDeviceLog() {
        DiagnosticsLog.shared.clear()
        refreshDeviceLog()
    }

    // MARK: - OpenMP threads

    /// Pushes the stored thread preference into the runtime at launch.
    ///
    /// Only runs when a choice was saved; the default is left alone so a fresh
    /// install uses whatever the runtime would have picked.
    private func restoreThreadPreference() async {
        let saved = UserDefaults.standard.object(forKey: Self.threadsKey) as? Int
        guard let saved = saved, saved > 0 else { return }
        isRestoringThreads = true
        threadOverride = saved
        isRestoringThreads = false
        await applyThreads(saved)
    }

    /// Applies a thread count, or restores the default when ``n`` is nil.
    ///
    /// The engine sets this on the runtime directly, so the next calculation
    /// picks it up; a run already in progress keeps the count it began with.
    func applyThreads(_ n: Int?) async {
        do {
            let setting = try await engine.setThreads(n)
            threadOverride = setting.overrideValue
            log("OpenMP threads: \(setting.threads) of \(setting.cores ?? 0) cores"
                + (setting.overrideValue == nil ? " (automatic)" : ""))
            // The footer reads the thread count out of the capabilities snapshot,
            // so it has to be refreshed for the change to be visible there.
            if let caps = try? await engine.capabilities() {
                capabilities = caps
            }
        } catch {
            report(error)
        }
    }

    /// Number of cores the device reports, for the picker's upper bound.
    var availableCores: Int {
        capabilities?.engine.cores ?? ProcessInfo.processInfo.processorCount
    }

    func apply(_ preset: MoleculePreset) {
        isPeriodic = false
        atomSpec = preset.atoms
        clearComputedResults()
        Task { await refreshGeometry() }
    }

    func applyPeriodicPreset(_ preset: PeriodicPreset) {
        isPeriodic = true
        atomSpec = preset.atoms
        latticeSpec = preset.lattice
        periodicDimension = preset.dimension
        kmeshA = preset.kmesh.count > 0 ? preset.kmesh[0] : 1
        kmeshB = preset.kmesh.count > 1 ? preset.kmesh[1] : 1
        kmeshC = preset.kmesh.count > 2 ? preset.kmesh[2] : 1
        if !calculation.supportsPeriodic {
            calculation = .dft
        }
        clearComputedResults()
        Task { await refreshGeometry() }
    }

    private func clearComputedResults() {
        result = nil
        scan = nil
        optimisation = nil
        perturbationRequestToken += 1
        perturbation = nil
        resonanceRequestToken += 1
        resonance = nil
        irRequestToken += 1
        irResult = nil
        nmrRequestToken += 1
        nmrResult = nil
        orbitalRequestToken += 1
        viewedOrbital = nil
        orbitalSurface = nil
        pendingOrbital = nil
        pendingOrbitalSource = nil
        lastRecordedOrbitalView = nil
        densityRequestToken += 1
        densitySurface = nil
        lastRecordedDensityView = nil
    }

    func refreshGeometry() async {
        let spec = atomSpec.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !spec.isEmpty else {
            geometry = nil
            return
        }
        await loadGeometry(atoms: spec)
    }

    /// Parses ``atoms`` and publishes the geometry.
    ///
    /// Separate from ``refreshGeometry`` because the history detail view
    /// rebuilds a saved picture from the entry's own atom notation, which is not
    /// necessarily what the builder currently holds.
    func loadGeometry(atoms: String) async {
        let spec = atoms.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !spec.isEmpty else {
            geometry = nil
            return
        }
        do {
            geometry = try await engine.geometry(atoms: spec)
        } catch {
            geometry = nil
            report(error)
        }
    }

    /// Replays a saved orbital view through the engine.
    ///
    /// Returns the surface rather than publishing it: a history entry is a
    /// picture of the past, and assigning it to ``orbitalSurface`` would make
    /// the live orbital viewer show it as if it were the current selection.
    func rebuildOrbitalView(_ record: OrbitalViewRecord, entry: HistoryEntry) async throws -> OrbitalSurface {
        try await engine.orbitalSurface(
            atoms: entry.atoms,
            index: record.index,
            source: record.source,
            method: record.method,
            basis: entry.basis,
            xc: entry.functional ?? "b3lyp",
            charge: entry.charge,
            spin: entry.spin,
            isovalue: record.isovalue)
    }

    /// Replays a saved density view through the engine.
    func rebuildDensityView(_ record: DensityViewRecord, entry: HistoryEntry) async throws -> DensitySurface {
        try await engine.densitySurface(
            atoms: entry.atoms,
            method: record.method,
            basis: entry.basis,
            xc: entry.functional ?? "b3lyp",
            charge: entry.charge,
            spin: entry.spin,
            level: record.level)
    }

    /// Runs the selected calculation.
    func run() async {
        isBusy = true
        busyLabel = LF("busy.running", calculation.rawValue)
        errorMessage = nil
        defer { isBusy = false }

        var include: [String] = []
        if !isPeriodic {
            if wantGrid { include.append("grid") }
            if wantLocalization { include.append("localization") }
        }
        include.append("mo")

        let spec = atomSpec
        let runBasis = activeBasis
        let lattice = isPeriodic ? parsedLattice : nil
        let dim = isPeriodic ? periodicDimension : nil
        let mesh = isPeriodic ? activeKmesh : nil
        do {
            let output: ScfResult
            switch calculation {
            case .scf:
                output = try await engine.scf(
                    atoms: spec, method: spin > 0 ? "ROHF" : "RHF",
                    basis: runBasis, charge: charge, spin: spin, include: include,
                    lattice: lattice, latticeUnit: "Angstrom",
                    dimension: dim, kmesh: mesh,
                    solvent: activeSolventKey, solventEps: activeSolventEps)
            case .dft:
                output = try await engine.dft(
                    atoms: spec, functional: functional, basis: runBasis,
                    charge: charge, spin: spin, include: include,
                    lattice: lattice, latticeUnit: "Angstrom",
                    dimension: dim, kmesh: mesh,
                    solvent: activeSolventKey, solventEps: activeSolventEps)
            case .optimise:
                // Geometry relaxation returns its own payload (coordinates,
                // trajectory) and its panel shows no orbital data, so it is
                // handled before the shared ScfResult path and asks for nothing
                // extra.
                await runOptimisation()
                return
            case .mp2:
                output = try await engine.mp2(
                    atoms: spec, reference: spin > 0 ? "ROHF" : "RHF",
                    basis: basis, charge: charge, spin: spin, include: include,
                    solvent: activeSolventKey, solventEps: activeSolventEps)
            case .ccsd:
                output = try await engine.ccsd(
                    atoms: spec, reference: spin > 0 ? "ROHF" : "RHF",
                    basis: basis, charge: charge, spin: spin, include: include,
                    solvent: activeSolventKey, solventEps: activeSolventEps)
            }
            result = output
            scan = nil
            optimisation = nil
            // The E(2) analysis belongs to the previous wavefunction, so a new
            // run clears it rather than leaving stale numbers on screen.
            perturbationRequestToken += 1
            perturbation = nil
            resonanceRequestToken += 1
            resonance = nil
            irRequestToken += 1
            irResult = nil
            nmrRequestToken += 1
            nmrResult = nil
            // A new run invalidates the orbital the viewer was drawing: the
            // cube belongs to the old wavefunction.
            orbitalRequestToken += 1
            viewedOrbital = nil
            orbitalSurface = nil
            pendingOrbital = nil
            pendingOrbitalSource = nil
            lastRecordedOrbitalView = nil
            // The density cloud belongs to the old wavefunction too, and the
            // screen refetches it when reopened.
            densityRequestToken += 1
            densitySurface = nil
            lastRecordedDensityView = nil
            logText = output.log
            screen = .results
            recordHistory(kind: historyKind(for: calculation),
                          method: output.method,
                          basis: runBasis,
                          functional: calculation.usesFunctional ? functional : nil,
                          atoms: spec,
                          charge: charge,
                          spin: spin,
                          energy: output.energy,
                          converged: output.converged,
                          wallTimeMs: output.wallTimeMs,
                          summary: output.converged
                              ? "converged in \(output.cycles) cycles"
                              : "not converged",
                          payload: output.json)
            log("\(output.method): E = \(String(format: "%.8f", output.energy)) Ha "
                + "in \(Int(output.wallTimeMs)) ms")
            if output.converged == false {
                log("warning: SCF did not converge in \(output.cycles) cycles")
            }
        } catch {
            report(error)
        }
    }

    /// Fetches the E(2) perturbation analysis and shows it.
    ///
    /// Kept out of ``run`` because it is a whole second mean-field solve on the
    /// localised orbitals, so it costs about as much as the run that produced the
    /// orbitals it analyses.  Fetching it for every calculation would roughly
    /// double the wait for a panel most runs never open.
    ///
    /// ``kind`` chooses the orbital set: `"clpo"` keeps lone pairs on their own
    /// atom, `"lpo"` does not.  The two give different numbers, so switching
    /// refetches rather than relabelling.
    func loadPerturbation(kind: String? = nil) async {
        guard let current = result else { return }
        let chosen = kind ?? perturbationKind
        // A periodic run has no localised molecular orbitals to analyse, and the
        // engine rejects it.  Checked here so the button reports why instead of
        // surfacing a bridge error.
        guard !current.periodic else {
            let message = L("results.e2.periodicUnsupported")
            errorMessage = message
            log("error: \(message)")
            return
        }

        perturbationKind = chosen
        perturbationRequestToken += 1
        let token = perturbationRequestToken
        errorMessage = nil
        isLoadingPerturbation = true
        defer {
            if token == perturbationRequestToken {
                isLoadingPerturbation = false
            }
        }
        do {
            let output = try await engine.perturbation(
                atoms: atomSpec,
                // The result's `method` is `METHOD/BASIS`; E(2) re-runs the mean
                // field, so it needs the method alone or the engine rejects it.
                method: current.referenceMethod(spin: spin),
                basis: basis,
                xc: functional,
                charge: charge,
                spin: spin,
                kind: chosen,
                solvent: activeSolventKey,
                solventEps: activeSolventEps)
            guard token == perturbationRequestToken else { return }
            perturbation = output
            log("E(2) over \(chosen.uppercased()): "
                + "\(output.interactionCount) interactions, total "
                + String(format: "%.4f", output.totalStabilizationKcal) + " kcal/mol")
            let refMethod = current.referenceMethod(spin: spin)
            recordHistory(
                kind: .perturbation,
                method: refMethod,
                basis: basis,
                functional: refMethod.hasSuffix("KS") ? functional : nil,
                atoms: atomSpec,
                charge: charge,
                spin: spin,
                energy: output.energy,
                converged: true,
                wallTimeMs: output.wallTimeMs,
                summary: String(format: "%d E(2) · %.2f kcal/mol", output.interactionCount, output.totalStabilizationKcal),
                payload: output.json)
        } catch {
            guard token == perturbationRequestToken else { return }
            perturbation = nil
            report(error)
        }
    }


    /// Fetches EzReson WFRT resonance analysis (open-source alternative to NRT).
    func loadResonance(mode: String? = nil, weightScheme: String? = nil) async {
        guard let current = result else { return }
        let chosenMode = mode ?? resonanceMode
        let chosenScheme = weightScheme ?? resonanceWeightScheme
        guard !current.periodic else {
            let message = L("results.resonance.periodicUnsupported")
            errorMessage = message
            log("error: \(message)")
            return
        }

        resonanceMode = chosenMode
        resonanceWeightScheme = chosenScheme
        resonanceRequestToken += 1
        let token = resonanceRequestToken
        errorMessage = nil
        isLoadingResonance = true
        defer {
            if token == resonanceRequestToken {
                isLoadingResonance = false
            }
        }
        do {
            let output = try await engine.resonance(
                atoms: atomSpec,
                method: current.referenceMethod(spin: spin),
                basis: basis,
                xc: functional,
                charge: charge,
                spin: spin,
                mode: chosenMode,
                weightScheme: chosenScheme,
                solvent: activeSolventKey,
                solventEps: activeSolventEps)
            guard token == resonanceRequestToken else { return }
            resonance = output
            log("EzReson (\(output.mode)/\(output.weightScheme)): "
                + "\(output.activeCount) structures, R="
                + String(format: "%.2f%%", output.reproducibilityPercent)
                + ", RE=" + String(format: "%.2f kcal/mol", output.resonanceEnergyKcal))
            let refMethod = current.referenceMethod(spin: spin)
            recordHistory(
                kind: .resonance,
                method: refMethod,
                basis: basis,
                functional: refMethod.hasSuffix("KS") ? functional : nil,
                atoms: atomSpec,
                charge: charge,
                spin: spin,
                energy: output.energy,
                converged: true,
                wallTimeMs: output.wallTimeMs,
                summary: String(format: "%d struct · R=%.1f%%", output.activeCount, output.reproducibilityPercent),
                payload: output.json)
        } catch {
            guard token == resonanceRequestToken else { return }
            resonance = nil
            report(error)
        }
    }


    /// Fetches first-principles harmonic IR spectrum & bond assignments.
    func loadIR() async {
        guard let current = result else { return }
        guard !current.periodic else {
            let message = L("results.ir.periodicUnsupported")
            errorMessage = message
            log("error: \(message)")
            return
        }
        irRequestToken += 1
        let token = irRequestToken
        let quality = irQuality
        let startedAt = Date()
        let progressURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("pyscf_ir_progress_\(UUID().uuidString).json")
        errorMessage = nil
        isLoadingIR = true
        irElapsedSeconds = 0
        irProgress = IRProgressState(
            stage: "init",
            fraction: 0.02,
            detailEn: "Starting IR calculation...",
            detailZh: "正在启动红外光谱计算..."
        )

        let poller = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 250_000_000)
                if Task.isCancelled { break }
                guard let self = self, self.irRequestToken == token, self.isLoadingIR else { break }
                self.irElapsedSeconds = Date().timeIntervalSince(startedAt)
                if let data = try? Data(contentsOf: progressURL),
                   let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                    let stage = obj["stage"] as? String ?? "running"
                    let frac = (obj["fraction"] as? NSNumber)?.doubleValue ?? 0.05
                    let en = obj["detailEn"] as? String ?? ""
                    let zh = obj["detailZh"] as? String ?? ""
                    self.irProgress = IRProgressState(stage: stage, fraction: frac, detailEn: en, detailZh: zh)
                }
            }
        }

        defer {
            poller.cancel()
            try? FileManager.default.removeItem(at: progressURL)
            if token == irRequestToken {
                isLoadingIR = false
                irProgress = nil
            }
        }
        do {
            let output = try await engine.ir(
                atoms: atomSpec,
                method: current.referenceMethod(spin: spin),
                basis: basis,
                xc: functional,
                charge: charge,
                spin: spin,
                solvent: activeSolventKey,
                solventEps: activeSolventEps,
                irQuality: quality.rawValue,
                progressFile: progressURL.path)
            guard token == irRequestToken else { return }
            irResult = output
            log("IR (\(output.method), \(output.irQuality), cache=\(output.scfCacheHit)): \(output.modes.count) modes, "
                + "ZPE=" + String(format: "%.5f Ha", output.zpeHa)
                + ", imaginary=\(output.imaginaryCount), "
                + String(format: "%.1fs", output.wallTimeMs / 1000.0))
            let refMethod = current.referenceMethod(spin: spin)
            recordHistory(
                kind: .ir,
                method: refMethod,
                basis: basis,
                functional: refMethod.hasSuffix("KS") ? functional : nil,
                atoms: atomSpec,
                charge: charge,
                spin: spin,
                energy: output.energy,
                converged: output.imaginaryCount == 0,
                wallTimeMs: output.wallTimeMs,
                summary: String(format: "%d modes · ZPE %.4f Ha", output.modes.count, output.zpeHa),
                payload: output.json)
        } catch {
            guard token == irRequestToken else { return }
            irResult = nil
            report(error)
        }
    }

    /// Fetches first-principles GIAO 1H and 13C NMR chemical shifts & 2D annotations.
    func loadNMR() async {
        guard let current = result else { return }
        guard !current.periodic else {
            let message = L("results.nmr.periodicUnsupported")
            errorMessage = message
            log("error: \(message)")
            return
        }
        guard spin == 0 else {
            let message = L("results.nmr.openShellUnsupported")
            errorMessage = message
            log("error: \(message)")
            return
        }
        nmrRequestToken += 1
        let token = nmrRequestToken
        errorMessage = nil
        isLoadingNMR = true
        defer {
            if token == nmrRequestToken {
                isLoadingNMR = false
            }
        }
        do {
            let output = try await engine.nmr(
                atoms: atomSpec,
                method: current.referenceMethod(spin: spin),
                basis: basis,
                xc: functional,
                charge: charge,
                spin: spin,
                solvent: activeSolventKey,
                solventEps: activeSolventEps)
            guard token == nmrRequestToken else { return }
            nmrResult = output
            log("NMR (\(output.method)): \(output.proton.peaks.count) 1H signals, "
                + "\(output.carbon.peaks.count) 13C signals")
            let refMethod = current.referenceMethod(spin: spin)
            recordHistory(
                kind: .nmr,
                method: refMethod,
                basis: basis,
                functional: refMethod.hasSuffix("KS") ? functional : nil,
                atoms: atomSpec,
                charge: charge,
                spin: spin,
                energy: output.energy,
                converged: true,
                wallTimeMs: output.wallTimeMs,
                summary: "\(output.proton.peaks.count) ¹H · \(output.carbon.peaks.count) ¹³C",
                payload: output.json)
        } catch {
            guard token == nmrRequestToken else { return }
            nmrResult = nil
            report(error)
        }
    }

    /// Fetches the isosurface of one orbital and shows it.
    ///
    /// Kept out of ``run`` because it is a second round trip: the orbital the
    /// user wants is not known until they pick one from the ladder, and
    /// computing a surface for every orbital up front would be many times the
    /// cost of the run that produced them.
    ///
    /// ``source`` selects a canonical MO or a localised orbital.  Localisation
    /// is re-run on the engine side for a localised pick, which is why switching
    /// source reloads rather than reusing the MO it was derived from.
    func loadOrbital(_ index: Int, source: String? = nil) async {
        guard let current = result, !current.periodic else { return }
        // The viewer draws the orbital on the molecule, so the geometry has to
        // be present even if the builder never refreshed it.
        if geometry == nil { await refreshGeometry() }
        let chosen = source ?? orbitalSource

        // Each request is a mean-field solve, and the requests do not finish in
        // the order they were made: a fast one started later can overtake a slow
        // one started earlier, which would leave the viewer showing an orbital
        // the user has already moved past.  Tag every request and keep only the
        // newest answer.
        orbitalRequestToken += 1
        let token = orbitalRequestToken
        isLoadingOrbital = true
        // Recorded before the await so the tapped button shows its selection at
        // once.  A localised orbital costs a mean-field solve, and a control
        // that does nothing visible for seconds is one the user taps again.
        pendingOrbital = index
        pendingOrbitalSource = chosen
        defer {
            if token == orbitalRequestToken {
                isLoadingOrbital = false
                pendingOrbital = nil
                pendingOrbitalSource = nil
            }
        }
        do {
            let surface = try await engine.orbitalSurface(
                atoms: atomSpec,
                index: index,
                source: chosen,
                method: calculation.usesFunctional
                    ? (spin > 0 ? "UKS" : "RKS") : (spin > 0 ? "ROHF" : "RHF"),
                basis: basis,
                xc: functional,
                charge: charge,
                spin: spin,
                isovalue: isovalueFraction,
                solvent: activeSolventKey,
                solventEps: activeSolventEps)
            guard token == orbitalRequestToken else { return }
            orbitalSource = chosen
            viewedOrbital = index
            orbitalSurface = surface
            if !surface.hasGeometry {
                log("\(surface.label): no envelope at this isovalue; raise it to shrink the surface")
            }
            // Recorded only once the surface is in hand, and only when the
            // *selection* changed: the isovalue slider refetches the same
            // orbital many times while it is dragged, and one entry per step
            // would bury the rest of the history.  A refinement of the picture
            // already on record is not a new thing to record.
            let key = "\(chosen)|\(index)"
            if key != lastRecordedOrbitalView {
                lastRecordedOrbitalView = key
                recordOrbitalView(surface)
            }
        } catch {
            guard token == orbitalRequestToken else { return }
            report(error)
        }
    }

    /// Redraws the current orbital at the current isovalue.
    func redrawOrbital() async {
        guard let index = viewedOrbital else { return }
        await loadOrbital(index, source: orbitalSource)
    }

    /// Switches which orbital source the viewer is showing.
    ///
    /// The request token is bumped so that a surface still being computed for
    /// the previous source is abandoned.  Without that its answer would arrive
    /// after this switch and write its own source back into ``orbitalSource``,
    /// silently undoing the choice -- and the button the user then tapped would
    /// load from a list that is no longer the one on screen.
    func selectOrbitalSource(_ source: String) {
        orbitalRequestToken += 1
        pendingOrbital = nil
        pendingOrbitalSource = nil
        viewedOrbital = nil
        orbitalSurface = nil
        orbitalSource = source
    }

    /// Redraws the current orbital once the isovalue has settled.
    ///
    /// The slider fires on every step of a drag, and each step would otherwise
    /// start its own solve and queue behind the ones before it.  Only the value
    /// the user stops on is wanted, so the request is deferred until the changes
    /// pause and dropped if another arrives first.
    func scheduleOrbitalRedraw() {
        guard viewedOrbital != nil else { return }
        orbitalRedrawToken += 1
        let token = orbitalRedrawToken
        Task {
            try? await Task.sleep(nanoseconds: 300_000_000)
            guard token == orbitalRedrawToken else { return }
            await redrawOrbital()
        }
    }

    /// Fetches the electron density as one atom-coloured surface and shows it in 3D.
    ///
    /// Kept out of ``run`` for the same reason the orbital surface is: it is a
    /// second round trip, and the mesh is only wanted when the Density screen is
    /// opened.  A run that never visits that screen never pays for it.
    func loadDensitySurface() async {
        guard let current = result, !current.periodic else { return }
        if geometry == nil { await refreshGeometry() }

        // Same request-token discipline as the orbital viewer: a slow earlier
        // request must not overwrite the answer the user is waiting for.
        densityRequestToken += 1
        let token = densityRequestToken
        isLoadingDensity = true
        defer {
            if token == densityRequestToken { isLoadingDensity = false }
        }
        do {
            let surface = try await engine.densitySurface(
                atoms: atomSpec,
                method: calculation.usesFunctional
                    ? (spin > 0 ? "UKS" : "RKS") : (spin > 0 ? "ROHF" : "RHF"),
                basis: basis,
                xc: functional,
                charge: charge,
                spin: spin,
                level: densityLevel,
                solvent: activeSolventKey,
                solventEps: activeSolventEps)
            guard token == densityRequestToken else { return }
            densitySurface = surface
            if !surface.hasGeometry {
                log("density: no surface produced geometry at this contour")
            }
            // Recorded once per distinct view, not once per fetch: reopening
            // the screen or stepping the detail control back and forth would
            // otherwise fill the history with the same surface.
            let key = String(format: "%.6f", surface.level)
            if key != lastRecordedDensityView {
                lastRecordedDensityView = key
                recordDensityView(surface)
            }
        } catch {
            guard token == densityRequestToken else { return }
            report(error)
        }
    }

    /// Switches the density contour the picture is drawn at and refetches it.
    func selectDensityLevel(_ level: Double) {
        densityLevel = level
        densityRequestToken += 1
        densitySurface = nil
        Task { await loadDensitySurface() }
    }

    /// Refetches the density once the detail control has settled.
    ///
    /// The picker is discrete, so unlike the isovalue slider there is no stream
    /// of intermediate values to coalesce; the deferral is here so a rapid
    /// sequence of choices issues only the last one.
    func scheduleDensityRedraw() {
        densityRedrawToken += 1
        let token = densityRedrawToken
        Task {
            try? await Task.sleep(nanoseconds: 250_000_000)
            guard token == densityRedrawToken else { return }
            await loadDensitySurface()
        }
    }

    /// Scans the potential-energy surface along the selected bond.
    func runBondScan() async {
        isBusy = true
        busyLabel = LF("busy.scanning", scanI, scanJ)
        errorMessage = nil
        defer { isBusy = false }
        do {
            let output = try await engine.bondScan(
                atoms: atomSpec, i: scanI, j: scanJ,
                method: spin > 0 ? "ROHF" : "RHF", basis: basis,
                charge: charge, spin: spin,
                solvent: activeSolventKey, solventEps: activeSolventEps)
            scan = output
            optimisation = nil
            screen = .results
            recordHistory(kind: .scan,
                          method: output.label,
                          basis: basis,
                          functional: nil,
                          atoms: atomSpec,
                          charge: charge,
                          spin: spin,
                          energy: output.minimumEnergy ?? 0,
                          converged: output.minimumEnergy != nil,
                          wallTimeMs: 0,
                          summary: output.minimumR.map {
                              String(format: "minimum at %.3f Å", $0)
                          } ?? "no minimum found",
                          payload: output.json)
            if let r = output.minimumR, let e = output.minimumEnergy {
                log("\(output.label) scan: minimum at \(String(format: "%.3f", r)) Å, "
                    + "\(String(format: "%.6f", e)) Ha")
            }
        } catch {
            report(error)
        }
    }

    /// Relaxes the geometry and, on success, leaves the optimised structure in
    /// the builder so the user can copy it out or run a single point on it.
    func runOptimisation(include: [String] = []) async {
        let runBasis = activeBasis
        let lattice = isPeriodic ? parsedLattice : nil
        let dim = isPeriodic ? periodicDimension : nil
        let mesh = isPeriodic ? activeKmesh : nil
        isBusy = true
        busyLabel = LF("busy.optimising", runBasis)
        errorMessage = nil
        defer { isBusy = false }
        do {
            let output = try await engine.optimise(
                atoms: atomSpec, method: spin > 0 ? "UKS" : "RKS", basis: runBasis, xc: functional,
                charge: charge, spin: spin, maxSteps: maxOptimisationSteps,
                gridLevel: relaxationAccuracy.gridLevel,
                relaxGridLevel: relaxationAccuracy.forcesProductionGrid
                    ? relaxationAccuracy.gridLevel : relaxationAccuracy.relaxGridLevel,
                densityFit: densityFit.requested,
                include: include,
                lattice: lattice,
                latticeUnit: "Angstrom",
                dimension: dim,
                kmesh: mesh,
                solvent: activeSolventKey,
                solventEps: activeSolventEps)
            optimisation = output
            scan = nil
            logText = output.log
            screen = .results
            recordHistory(kind: .optimise,
                          method: output.method,
                          basis: runBasis,
                          functional: output.functional ?? functional,
                          atoms: atomSpec,
                          charge: charge,
                          spin: spin,
                          energy: output.energy,
                          converged: output.converged,
                          wallTimeMs: output.wallTimeMs,
                          summary: output.converged
                              ? "relaxed in \(output.steps) steps"
                              : "not converged",
                          payload: output.json)
            log("\(output.method): optimised in \(output.steps) steps, "
                + "E = \(String(format: "%.8f", output.energy)) Ha, "
                + "max|grad| = \(String(format: "%.2e", output.maxGradient))")
            if output.converged {
                log("optimised geometry: \(output.optimisedAtoms)")
            } else {
                log("warning: relaxation did not converge — \(output.message)")
            }
        } catch {
            report(error)
        }
    }

    /// Puts the optimised coordinates back into the builder's atom field.
    func adoptOptimisedGeometry() {
        guard let output = optimisation else { return }
        atomSpec = output.optimisedAtoms
        clearComputedResults()
        Task { await refreshGeometry() }
        log("loaded the optimised geometry into the builder")
    }

    /// Records in the log that the coordinates reached the clipboard, so the
    /// action is visible even though the pasteboard is silent.
    func noteCoordinatesCopied() {
        log("optimised coordinates copied to the clipboard")
    }

    // MARK: - Helpers

    private func log(_ line: String) {
        let stamp = DateFormatter.localizedString(from: Date(), dateStyle: .none, timeStyle: .medium)
        logText = "[\(stamp)] \(line)\n" + logText
    }

    private func report(_ error: Error) {
        let message = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
        errorMessage = message
        log("error: \(message)")
    }

    /// Calls the Python builder cleanup engine (auto-H + VSEPR 3D relaxation).
    func cleanupMolecule(atoms: [EditorAtom], bonds: [EditorBond]) async -> CleanupResult? {
        do {
            let result = try await engine.cleanupMolecule(atoms: atoms, bonds: bonds, addHydrogens: true)
            errorMessage = nil
            return result
        } catch {
            report(error)
            return nil
        }
    }
}
