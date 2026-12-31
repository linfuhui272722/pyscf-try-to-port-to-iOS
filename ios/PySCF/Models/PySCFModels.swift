// PySCFModels.swift
//
// Swift mirrors of the JSON payloads produced by ``pyscf_mobile.bridge``.
//
// The Python side emits plain JSON objects, so decoding goes through
// JSONSerialization and a small set of typed accessors rather than Codable.
// That keeps the Swift types tolerant of the optional fields the engine adds
// only when they were requested (``grid``, ``moCoefficients``, ...).

import Foundation

// MARK: - JSON helpers

/// A JSON object with typed, failure-reporting field access.
struct JSONObject {
    let raw: [String: Any]

    init(_ raw: [String: Any]) {
        self.raw = raw
    }

    func value<T>(_ key: String) -> T? {
        raw[key] as? T
    }

    func required<T>(_ key: String, _ type: T.Type) throws -> T {
        guard let value = raw[key] as? T else {
            throw RPCError.malformedResponse("missing or mistyped field '\(key)'")
        }
        return value
    }

    func number(_ key: String) -> Double? {
        if let d = raw[key] as? Double { return d }
        if let i = raw[key] as? Int { return Double(i) }
        if let n = raw[key] as? NSNumber { return n.doubleValue }
        return nil
    }

    func integer(_ key: String) -> Int? {
        if let i = raw[key] as? Int { return i }
        if let n = raw[key] as? NSNumber { return n.intValue }
        return nil
    }

    func doubles(_ key: String) -> [Double] {
        (raw[key] as? [Any])?.compactMap { ($0 as? NSNumber)?.doubleValue } ?? []
    }

    func integers(_ key: String) -> [Int] {
        (raw[key] as? [Any])?.compactMap { ($0 as? NSNumber)?.intValue } ?? []
    }

    func strings(_ key: String) -> [String] {
        raw[key] as? [String] ?? []
    }

    func object(_ key: String) -> JSONObject? {
        (raw[key] as? [String: Any]).map(JSONObject.init)
    }

    func objects(_ key: String) -> [JSONObject] {
        (raw[key] as? [[String: Any]])?.map(JSONObject.init) ?? []
    }

    func doubleMap(_ key: String) -> [String: Double] {
        guard let dict = raw[key] as? [String: Any] else { return [:] }
        return dict.compactMapValues { ($0 as? NSNumber)?.doubleValue }
    }

    func intMap(_ key: String) -> [String: Int] {
        guard let dict = raw[key] as? [String: Any] else { return [:] }
        return dict.compactMapValues { ($0 as? NSNumber)?.intValue }
    }

    func boolMap(_ key: String) -> [String: Bool] {
        guard let dict = raw[key] as? [String: Any] else { return [:] }
        return dict.compactMapValues { $0 as? Bool }
    }

    /// Renders the whole object as indented JSON, for the diagnostics screen.
    func prettyPrinted() -> String {
        guard let data = try? JSONSerialization.data(withJSONObject: raw,
                                                      options: [.prettyPrinted, .sortedKeys]),
              let text = String(data: data, encoding: .utf8)
        else {
            return "\(raw)"
        }
        return text
    }

    /// Renders the ``data`` field of an error object as text.
    ///
    /// The engine sends a string for simple failures and an object carrying a
    /// kind or a traceback for richer ones. Both must survive, because the
    /// traceback is the only clue when the interpreter fails to boot.
    func detailString() -> String? {
        if let text = raw["data"] as? String { return text }
        if let dict = raw["data"] as? [String: Any] {
            for key in ["traceback", "message", "kind", "error"] {
                if let text = dict[key] as? String, !text.isEmpty { return text }
            }
            if let data = try? JSONSerialization.data(withJSONObject: dict, options: [.sortedKeys]),
               let text = String(data: data, encoding: .utf8) {
                return text
            }
        }
        return nil
    }
}

// MARK: - Errors

enum RPCError: LocalizedError {
    case transport(String)
    case malformedResponse(String)
    case engine(code: Int, message: String, detail: String?)

    var errorDescription: String? {
        switch self {
        case .transport(let detail):
            return detail
        case .malformedResponse(let detail):
            return "Malformed engine response: \(detail)"
        case .engine(_, let message, let detail):
            return detail.map { "\(message) — \($0)" } ?? message
        }
    }
}

// MARK: - Envelope

/// One decoded JSON-RPC response.
enum RPCResponse {
    case result(JSONObject)
    case failure(RPCError)

    /// Decodes the envelope produced by ``bridge.handle_json``.
    ///
    /// The engine always nests the payload under ``result``, e.g.
    /// ``{"jsonrpc": "2.0", "id": 1, "result": {...}}``. Callers read the
    /// payload's own fields, so unwrap that level here.
    static func decode(_ json: String) throws -> RPCResponse {
        guard let data = json.data(using: .utf8),
              let root = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            throw RPCError.malformedResponse("response was not a JSON object")
        }
        let object = JSONObject(root)
        if let error = object.object("error") {
            throw RPCError.engine(
                code: error.integer("code") ?? -32603,
                message: error.value("message") as String? ?? "unknown engine error",
                detail: error.detailString()
            )
        }
        guard let result = object.object("result") else {
            throw RPCError.malformedResponse("response has neither 'result' nor 'error'")
        }
        return .result(result)
    }
}

// MARK: - Engine status

struct EngineStatus {
    var available: Bool
    var error: String?
    var traceback: String?
    var version: String
    var numpyVersion: String
    var libraries: [String: Bool]
    /// Worker threads PySCF will use. 1 means the build is serial; the UI shows
    /// it so OpenMP can be confirmed on device, where the build host cannot.
    var threads: Int?
    var threadsError: String?
    /// The user's chosen thread count, or nil when the runtime decides. Kept
    /// apart from ``threads`` so the picker can show "automatic" as its own
    /// state instead of the number that state resolves to.
    var threadOverride: Int?
    var maxThreads: Int?
    var cores: Int?

    init(_ json: JSONObject) {
        available = json.value("available") as Bool? ?? false
        error = json.value("error") as String?
        traceback = json.value("traceback") as String?
        version = json.value("version") as String? ?? "unknown"
        numpyVersion = json.value("numpy") as String? ?? "unknown"
        libraries = json.boolMap("libraries")
        threads = json.integer("threads")
        threadsError = json.value("threadsError") as String?
        threadOverride = json.integer("threadOverride")
        maxThreads = json.integer("maxThreads")
        cores = json.integer("cores")
    }
}

/// Result of reading or writing the OpenMP thread setting.
struct ThreadSetting {
    /// What the runtime reports, which equals the override once one is set and
    /// the core count otherwise.
    var threads: Int
    /// The user's choice, or nil when the runtime decides. Named ``overrideValue``
    /// because ``override`` is a declaration keyword in Swift.
    var overrideValue: Int?
    var maxThreads: Int
    var cores: Int?

    init(_ json: JSONObject) {
        threads = json.integer("threads") ?? 1
        overrideValue = json.integer("override")
        maxThreads = json.integer("maxThreads") ?? 64
        cores = json.integer("cores")
    }
}

/// Static description of the API surface, fetched once at launch.
struct Capabilities {
    var protocolVersion: Int
    var packageVersion: String
    var engine: EngineStatus
    var methods: [String]
    var basisSets: [String]
    var periodicBasisSets: [String]
    var functionals: [String]
    var availableMethods: [String]

    init(_ json: JSONObject) {
        protocolVersion = json.integer("protocolVersion") ?? 0
        packageVersion = json.value("packageVersion") as String? ?? "0.0.0"
        engine = EngineStatus(json.object("engine") ?? JSONObject([:]))
        methods = json.strings("methods")
        basisSets = json.strings("basisSets")
        periodicBasisSets = json.strings("periodicBasisSets")
        functionals = json.strings("functionals")
        availableMethods = json.strings("methodsAvailable")
    }
}

// MARK: - Periodic table

struct Element: Identifiable, Hashable {
    var z: Int
    var symbol: String
    var name: String
    var mass: Double
    var covalentRadius: Double
    var electronegativity: Double
    /// Hex string such as ``#ff0d0d`` from the engine's CPK palette.
    var colorHex: String

    var id: Int { z }

    init(_ json: JSONObject) {
        z = json.integer("z") ?? 0
        symbol = json.value("symbol") as String? ?? "?"
        name = json.value("name") as String? ?? "Unknown"
        mass = json.number("mass") ?? 0
        covalentRadius = json.number("covalentRadius") ?? 0
        electronegativity = json.number("electronegativity") ?? 0
        colorHex = json.value("color") as String? ?? "#808080"
    }
}

// MARK: - Presets

struct MoleculePreset: Identifiable, Hashable {
    var id: String
    var name: String
    var atoms: String
    var formula: String

    init(_ json: JSONObject) {
        id = json.value("id") as String? ?? UUID().uuidString
        name = json.value("name") as String? ?? "Molecule"
        atoms = json.value("atoms") as String? ?? ""
        formula = json.value("formula") as String? ?? ""
    }
}

/// Presets plus the method/basis/functional menus offered by the engine.
struct PresetCatalog {
    var presets: [MoleculePreset] = []
    var basisSets: [String] = []
    var periodicBasisSets: [String] = []
    var functionals: [String] = []
    var methods: [String] = []

    init(_ json: JSONObject) {
        presets = json.objects("presets").map(MoleculePreset.init)
        basisSets = json.strings("basisSets")
        periodicBasisSets = json.strings("periodicBasisSets")
        functionals = json.strings("functionals")
        methods = json.strings("methods")
    }
}

// MARK: - Geometry

struct Bond: Identifiable, Hashable {
    var i: Int
    var j: Int
    var a: String
    var b: String
    var length: Double

    var id: String { "\(i)-\(j)" }

    init(_ json: JSONObject) {
        i = json.integer("i") ?? 0
        j = json.integer("j") ?? 0
        a = json.value("a") as String? ?? "?"
        b = json.value("b") as String? ?? "?"
        length = json.number("length") ?? 0
    }
}

struct BondAngle: Identifiable, Hashable {
    var centre: Int
    var i: Int
    var j: Int
    var label: String
    var angle: Double

    var id: String { "\(i)-\(centre)-\(j)" }

    init(_ json: JSONObject) {
        centre = json.integer("centre") ?? 0
        i = json.integer("i") ?? 0
        j = json.integer("j") ?? 0
        label = json.value("label") as String? ?? ""
        angle = json.number("angle") ?? 0
    }
}

struct RotationalInertia {
    /// Principal moments in atomic units.
    var moments: [Double]
    /// Rotational constants in gigahertz.
    var rotationalConstantsGHz: [Double]

    init(_ json: JSONObject) {
        moments = json.doubles("moments")
        rotationalConstantsGHz = json.doubles("rotationalConstantsGHz")
    }
}

struct PlacedAtom: Identifiable, Hashable {
    var index: Int
    var element: String
    var xyz: [Double]

    var id: Int { index }

    init(_ json: JSONObject) {
        index = json.integer("index") ?? 0
        element = json.value("element") as String? ?? "?"
        xyz = json.doubles("xyz")
    }
}

struct GeometryDescription {
    var formula: String
    var atomCount: Int
    var mass: Double
    var centreOfMass: [Double]
    var atoms: [PlacedAtom]
    var bonds: [Bond]
    var angles: [BondAngle]
    var inertia: RotationalInertia

    init(_ json: JSONObject) {
        formula = json.value("formula") as String? ?? ""
        atomCount = json.integer("atomCount") ?? 0
        mass = json.number("mass") ?? 0
        centreOfMass = json.doubles("centreOfMass")
        atoms = json.objects("atoms").map(PlacedAtom.init)
        bonds = json.objects("bonds").map(Bond.init)
        angles = json.objects("angles").map(BondAngle.init)
        inertia = RotationalInertia(json.object("inertia") ?? JSONObject([:]))
    }
}

// MARK: - Results

struct Dipole {
    var vector: [Double]
    var magnitude: Double

    init(_ json: JSONObject) {
        vector = json.doubles("vector")
        magnitude = json.number("magnitude") ?? 0
    }
}

struct AtomCharge: Identifiable, Hashable {
    var index: Int
    var element: String
    var charge: Double
    var spin: Double?

    var id: Int { index }

    init(_ json: JSONObject) {
        index = json.integer("index") ?? 0
        element = json.value("element") as String? ?? "?"
        charge = json.number("charge") ?? 0
        spin = json.number("spin")
    }
}

struct MullikenAnalysis {
    var perAtom: [AtomCharge]
    var perElement: [String: Double]
    var spinDensities: [Double]

    init(_ json: JSONObject) {
        perAtom = json.objects("perAtom").map(AtomCharge.init)
        perElement = json.doubleMap("perElement")
        spinDensities = json.doubles("spinDensities")
    }
}

/// Natural population analysis (NPA), the population half of NBO theory.
///
/// The natural atomic orbitals are the eigenvectors of the atomic blocks of the
/// density, so these charges depend far less on the basis set than Mulliken's
/// do: water's oxygen is near -0.95 in 6-31G, 6-31G* and cc-pVDZ alike, where
/// Mulliken moves by more than half an electron over the same three bases. Both
/// are shown for that reason.
///
/// The numbers come from a port of JANPA 2.02 (see
/// `src/pyscf_mobile/natural_orbitals.py`), which reproduces the reference
/// program's charges and bond orders to the last digit.
///
/// The second-order perturbation energies E(2) that the NBO program also
/// produces are reported separately, as ``PerturbationResult``, and are *not* a
/// product of this analysis: they come from the CLPO/LPO Lewis orbitals rather
/// than from the iterative NBO transformation, which JANPA does not implement.
/// The two are different orbital sets, so the numbers are not interchangeable
/// with an NBO program's.
struct NaturalPopulationAnalysis {
    var perAtom: [NaturalAtom]
    var perElement: [String: Double]
    var nElectrons: Int
    var totalPopulation: Double
    var sumRuleOk: Bool
    var analysisMethod: String

    init(_ json: JSONObject) {
        perAtom = json.objects("perAtom").map(NaturalAtom.init)
        perElement = json.doubleMap("perElement")
        nElectrons = json.integer("nElectrons") ?? 0
        totalPopulation = json.number("totalPopulation") ?? 0
        sumRuleOk = json.value("sumRuleOk") as Bool? ?? false
        analysisMethod = json.value("analysisMethod") as String? ?? ""
    }
}

/// One atom's natural charge and population, with its natural electron
/// configuration.
struct NaturalAtom: Identifiable, Hashable {
    var index: Int
    var element: String
    var population: Double
    var charge: Double
    /// Shell label to occupancy, e.g. `["1s": 2.0, "2s": 1.76, "2p": 5.18]`.
    var configuration: [String: Double]

    var id: Int { index }

    init(_ json: JSONObject) {
        index = json.integer("index") ?? 0
        element = json.value("element") as String? ?? "?"
        population = json.number("population") ?? 0
        charge = json.number("charge") ?? 0
        configuration = json.doubleMap("configuration")
    }

    /// The configuration as JANPA prints it, core shells first: `1s(2) 2s(1.76)`.
    ///
    /// The shell labels sort by principal quantum number then by angular
    /// momentum, which the numeric prefix and the letter give in that order.
    var configurationText: String {
        let ordered = configuration.keys.sorted { left, right in
            let (ln, ll) = NaturalAtom.split(left)
            let (rn, rl) = NaturalAtom.split(right)
            return ln == rn ? ll < rl : ln < rn
        }
        let parts = ordered.map { shell -> String in
            String(format: "%@(%.2f)", shell, configuration[shell] ?? 0)
        }
        return parts.joined(separator: " ")
    }

    private static func split(_ shell: String) -> (Int, String) {
        let digits = shell.prefix { $0.isNumber }
        return (Int(digits) ?? 0, String(shell.dropFirst(digits.count)))
    }
}

/// The natural atomic orbitals themselves, with their occupancies.
///
/// The minimal-basis (NMB) and Rydberg (NRB) counts are the split JANPA makes
/// by comparing each orbital's rank within its centre and angular momentum
/// against the ground-state configuration table. The orthogonality error is the
/// self-check: the NAO overlap must be the unit matrix, so anything above
/// machine precision means a step of the transformation is wrong.
struct NaturalOrbitals {
    var orbitals: [NaturalOrbital]
    var angularPopulations: [[String: Double]]
    var nmbFunctions: Int
    var nrbFunctions: Int
    var orthogonalityError: Double
    var analysisMethod: String

    init(_ json: JSONObject) {
        orbitals = json.objects("orbitals").map(NaturalOrbital.init)
        angularPopulations = json.objects("angularPopulations").map { $0.doubleMap("") }
        nmbFunctions = json.integer("nmbFunctions") ?? 0
        nrbFunctions = json.integer("nrbFunctions") ?? 0
        orthogonalityError = json.number("orthogonalityError") ?? 0
        analysisMethod = json.value("analysisMethod") as String? ?? ""
    }

    /// The orbitals of one atom, most occupied first.
    func orbitals(ofAtom atom: Int) -> [NaturalOrbital] {
        orbitals
            .filter { $0.atom == atom }
            .sorted { $0.occupation > $1.occupation }
    }
}

/// One natural atomic orbital.
struct NaturalOrbital: Identifiable, Hashable {
    var index: Int
    var atom: Int
    var element: String
    var angular: String
    var occupation: Double
    var rydberg: Bool
    var leadingAo: Int
    var leadingCoefficient: Double

    var id: Int { index }

    /// A human-readable name, in the style JANPA prints: `A1: R3*s(0)`.
    var label: String { "\(element)\(atom + 1) \(angular)" }

    init(_ json: JSONObject) {
        index = json.integer("index") ?? 0
        atom = json.integer("atom") ?? 0
        element = json.value("element") as String? ?? "?"
        angular = json.value("angular") as String? ?? "s"
        occupation = json.number("occupancy") ?? 0
        rydberg = json.value("rydberg") as Bool? ?? false
        leadingAo = json.integer("leadingAo") ?? 0
        leadingCoefficient = json.number("leadingCoefficient") ?? 0
    }
}

/// Wiberg-Mayer bond orders computed in the natural atomic orbital basis.
///
/// ``matrix`` holds bond orders off the diagonal and each atom's valence on it.
/// ``valences`` repeats the diagonal as a flat list, which is what a summary
/// line wants.
struct WibergAnalysis {
    var matrix: [[Double]]
    var atoms: [String]
    var valences: [Double]
    var bonds: [WibergBond]
    var analysisMethod: String

    init(_ json: JSONObject) {
        matrix = (json.raw["matrix"] as? [[Any]])?
            .map { $0.compactMap { ($0 as? NSNumber)?.doubleValue } } ?? []
        atoms = json.strings("atoms")
        valences = json.doubles("valences")
        bonds = json.objects("bonds").map(WibergBond.init)
        analysisMethod = json.value("analysisMethod") as String? ?? ""
    }
}

/// One Wiberg bond order between two atoms.
struct WibergBond: Identifiable, Hashable {
    var i: Int
    var j: Int
    var elements: [String]
    var order: Double
    var distance: Double

    var id: String { "\(i)-\(j)" }
    var label: String {
        let a = elements.first ?? "?"
        let b = elements.count > 1 ? elements[1] : "?"
        return "\(a)\(i + 1)-\(b)\(j + 1)"
    }

    init(_ json: JSONObject) {
        i = json.integer("i") ?? 0
        j = json.integer("j") ?? 0
        elements = json.strings("elements")
        order = json.number("order") ?? 0
        distance = json.number("distance") ?? 0
    }
}

/// One bond with its Mayer bond order.
struct MayerBond: Identifiable, Hashable {
    var i: Int
    var j: Int
    var a: String
    var b: String
    var order: Double

    var id: String { "\(i)-\(j)" }
    var label: String { "\(a)\(i + 1)-\(b)\(j + 1)" }

    init(_ json: JSONObject) {
        i = json.integer("i") ?? 0
        j = json.integer("j") ?? 0
        a = json.value("a") as String? ?? "?"
        b = json.value("b") as String? ?? "?"
        order = json.number("order") ?? 0
    }
}

/// Localised property-optimised orbitals: JANPA's LPO and CLPO.
///
/// The natural atomic orbitals delocalise the density; these orbitals undo
/// that, rotating each atom's NAOs into hybrids and pairing the hybrids of
/// neighbouring atoms into bonds. LPO maximises the sum of squared occupations
/// and so splits lone pairs into bent bonds; CLPO maximises only the bonding
/// and lone-pair occupations, which keeps each lone pair on the atom that owns
/// it and so reads as a Lewis structure. Water is the clearest case: LPO finds
/// three bonding orbitals and two lone pairs, CLPO finds two and three.
///
/// The numbers come from a port of JANPA 2.02 (see
/// `src/pyscf_mobile/localized_orbitals.py`), which reproduces the reference
/// program's orbital occupancies and counts to its printed precision.
struct LocalizedOrbitals {
    var kind: String
    var orbitals: [LocalizedOrbital]
    /// Two-centre bonding orbitals per atom: the chemical valence.
    var valences: [Int]
    var occupancySummary: [String: Double]
    var counts: [String: Int]
    var analysisMethod: String

    init(_ json: JSONObject) {
        kind = json.value("kind") as String? ?? ""
        orbitals = json.objects("orbitals").map(LocalizedOrbital.init)
        valences = json.integers("valences")
        occupancySummary = json.doubleMap("occupancySummary")
        counts = json.intMap("counts")
        analysisMethod = json.value("analysisMethod") as String? ?? ""
    }

    var isCLPO: Bool { kind == "CLPO" }

    /// The two-centre bonds, strongest first.
    var bonds: [LocalizedOrbital] {
        orbitals.filter { $0.type == "bonding" }.sorted { $0.occupancy > $1.occupancy }
    }

    /// The one-centre lone pairs, strongest first.
    var lonePairs: [LocalizedOrbital] {
        orbitals.filter { $0.type == "lonePairs" }.sorted { $0.occupancy > $1.occupancy }
    }
}

/// One localised orbital: a two-centre bond, a lone pair or an empty orbital.
struct LocalizedOrbital: Identifiable, Hashable {
    var type: String
    var occupancy: Double
    var centres: [Int]
    var elements: [String]
    var label: String
    var ionicCharacter: Double?
    var composition: [LocalizedOrbitalComponent]

    var id: String { "\(label)-\(centres.map(String.init).joined(separator: "-"))-\(type)" }

    var isBond: Bool { type == "bonding" }
    var isLonePair: Bool { type == "lonePairs" }

    init(_ json: JSONObject) {
        type = json.value("type") as String? ?? ""
        occupancy = json.number("occupancy") ?? 0
        centres = json.integers("centres")
        elements = json.strings("elements")
        label = json.value("label") as String? ?? ""
        ionicCharacter = json.number("ionicCharacter")
        composition = json.objects("composition").map(LocalizedOrbitalComponent.init)
    }
}

/// An intrinsic localisation result: Pipek-Mezey, Foster-Boys or ER.
///
/// Distinct from ``LocalizedOrbitals``, which holds JANPA's LPO/CLPO orbitals
/// built on natural atomic orbitals.  These methods rotate the canonical
/// occupied orbitals so that a property of the orbitals themselves is
/// stationary, so there are no hybrids and no two-centre labels -- what is
/// carried is the objective, the Foster-Boys centroids, and how the Mulliken
/// population of each orbital is spread over the atoms.
struct LocalizationResult {
    var localization: String
    var family: String
    var population: String
    var sweeps: Int
    var objective: Double
    /// One `[x, y, z]` centroid per orbital, in Bohr.
    var centroids: [[Double]]
    /// Per-atom Mulliken populations, `perAtom[atom][orbital]`.
    var perAtom: [[Double]]
    /// The same numbers as percentages, for display.
    var percent: [[Double]]
    /// The localised columns that are valence, as indices into the column set.
    /// Empty when the engine could not classify them, which the viewer reads as
    /// "no filtering available" rather than as "everything is core".
    var valenceOrbitals: [Int]
    var analysisMethod: String

    init(_ json: JSONObject) {
        localization = json.value("localization") as String? ?? ""
        family = json.value("family") as String? ?? ""
        population = json.value("population") as String? ?? ""
        sweeps = json.integer("sweeps") ?? 0
        objective = json.number("objective") ?? 0
        centroids = (json.raw["centroids"] as? [[Any]])?
            .map { $0.compactMap { ($0 as? NSNumber)?.doubleValue } } ?? []
        let compositions = json.object("compositions")
        perAtom = compositions?.raw["perAtom"] as? [[Double]] ?? []
        percent = compositions?.raw["percent"] as? [[Double]] ?? []
        valenceOrbitals = json.integers("valenceOrbitals")
        analysisMethod = json.value("analysisMethod") as String? ?? ""
    }

    var orbitalCount: Int { centroids.count }

    /// The population of one orbital on one atom, or `nil` if absent.
    func population(atom: Int, orbital: Int) -> Double? {
        guard atom >= 0, atom < perAtom.count else { return nil }
        let row = perAtom[atom]
        guard orbital >= 0, orbital < row.count else { return nil }
        return row[orbital]
    }

    /// The atoms an orbital sits on, heaviest contribution first.
    ///
    /// A threshold rather than a fixed count, because a localised orbital is
    /// supposed to be dominated by one or two centres: a diffuse or a
    /// delocalised one is worth seeing as such, not padded out to two atoms.
    func centres(ofOrbital orbital: Int, threshold: Double = 0.10) -> [Int] {
        (0..<perAtom.count)
            .compactMap { atom -> (Int, Double)? in
                guard let value = population(atom: atom, orbital: orbital) else { return nil }
                return value >= threshold ? (atom, value) : nil
            }
            .sorted { $0.1 > $1.1 }
            .map(\.0)
    }
}


/// One hybrid's share of a localised orbital.
struct LocalizedOrbitalComponent: Identifiable, Hashable {
    var centre: Int
    var element: String
    var hybrid: Int
    var coefficient: Double

    var id: Int { centre }

    init(_ json: JSONObject) {
        centre = json.integer("centre") ?? 0
        element = json.value("element") as String? ?? "?"
        hybrid = json.integer("hybrid") ?? 0
        coefficient = json.number("coefficient") ?? 0
    }
}

/// Mayer bond orders plus the sum rule that validates them.
///
/// ``total`` sums every B_AB over all atom pairs including the diagonal terms,
/// and must equal ``expectedTotal`` (twice the electron count). The two are
/// carried together so the UI can flag a mismatch rather than presenting a
/// plausible-looking number that is actually wrong.
struct MayerAnalysis {
    var bonds: [MayerBond]
    var matrix: [[Double]]
    var total: Double
    var expectedTotal: Double

    var isValid: Bool { abs(total - expectedTotal) < 1e-4 }

    init(_ json: JSONObject) {
        bonds = json.objects("bonds").map(MayerBond.init)
        matrix = (json.raw["matrix"] as? [[Any]])?
            .map { $0.compactMap { ($0 as? NSNumber)?.doubleValue } } ?? []
        total = json.number("total") ?? 0
        expectedTotal = json.number("expectedTotal") ?? 0
    }
}

/// Electron-density cube produced when ``include: ["grid"]`` is requested.
///
/// ``values`` is flattened C-order over ``shape`` with x slowest and z fastest,
/// matching the numpy ``indexing="ij"`` layout the engine uses.
struct DensityGrid {
    var shape: [Int]
    var origin: [Double]
    var step: [Double]
    var values: [Double]

    var count: Int { values.count }

    init(_ json: JSONObject) {
        shape = json.integers("shape")
        origin = json.doubles("origin")
        let scalarStep = json.number("step")
        step = json.doubles("step")
        if step.isEmpty, let scalarStep = scalarStep {
            step = [Double](repeating: scalarStep, count: max(shape.count, 3))
        }
        values = json.doubles("values")
    }

    /// Looks up a voxel, returning ``nil`` for out-of-range indices.
    func value(x: Int, y: Int, z: Int) -> Double? {
        guard shape.count == 3 else { return nil }
        let (nx, ny, nz) = (shape[0], shape[1], shape[2])
        guard x >= 0, x < nx, y >= 0, y < ny, z >= 0, z < nz else { return nil }
        return values[(x * ny + y) * nz + z]
    }
}

/// One phase of an orbital as a triangle mesh, in ångström.
///
/// The vertices are already in the molecule's own frame, so a renderer adds
/// them to the ball-and-stick scene without a transform. ``normals`` are the
/// field's gradient, which makes the shading smooth across a lobe rather than
/// faceted; they are the reason the winding order of ``indices`` can be
/// ignored, since the lighting does not depend on it.
struct OrbitalPhase {
    var vertices: [SIMD3<Float>]
    var normals: [SIMD3<Float>]
    /// Triangle corners, three per triangle, indexing ``vertices``.
    var indices: [Int32]

    var triangleCount: Int { indices.count / 3 }
    var isEmpty: Bool { indices.isEmpty }

    init(_ json: JSONObject) {
        vertices = OrbitalPhase.points(json.raw["vertices"])
        normals = OrbitalPhase.points(json.raw["normals"])
        indices = json.integers("indices").map(Int32.init)
    }

    /// A coordinate list as one vector per point.
    ///
    /// The engine emits one ``[x, y, z]`` array per point, which is what makes
    /// the payload readable when a mesh is inspected by hand; a flat triple
    /// list is accepted too so a future change on either side does not silently
    /// decode to an empty mesh.  That failure mode is why this takes ``Any``:
    /// a nested array read with the flat accessor yields no vertices at all,
    /// while the triangle count stays right, and the mesh then renders as
    /// nothing.
    private static func points(_ raw: Any?) -> [SIMD3<Float>] {
        guard let raw = raw as? [Any] else { return [] }

        // One array per point.
        if let rows = raw as? [[NSNumber]] {
            return rows.compactMap { row in
                guard row.count >= 3 else { return nil }
                return SIMD3<Float>(
                    row[0].floatValue, row[1].floatValue, row[2].floatValue)
            }
        }

        // A single flat triple list.
        let flat = raw.compactMap { ($0 as? NSNumber)?.doubleValue }
        guard flat.count >= 3 else { return [] }
        var result: [SIMD3<Float>] = []
        result.reserveCapacity(flat.count / 3)
        var index = 0
        while index + 2 < flat.count {
            result.append(SIMD3<Float>(
                Float(flat[index]), Float(flat[index + 1]), Float(flat[index + 2])
            ))
            index += 3
        }
        return result
    }
}

/// One atom's contribution of one angular momentum to an orbital.
///
/// ``angular`` is ``"s"``, ``"p"``, ``"d"`` or ``"f"`` -- the angular momentum
/// only, never a principal number.  A label like ``3p`` would name an atomic
/// orbital a split-valence basis does not contain: PySCF numbers the shells of
/// each angular momentum separately, so oxygen's two valence p shells come out
/// as ``2p`` and ``3p`` although both are 2p functions.
struct OrbitalComponent: Identifiable, Hashable {
    var atom: Int
    var element: String
    var angular: String
    var percent: Double

    var id: String { "\(atom)-\(angular)" }

    init(_ json: JSONObject) {
        atom = json.integer("atom") ?? 0
        element = json.value("element") as String? ?? ""
        angular = json.value("angular") as String? ?? ""
        percent = json.number("percent") ?? 0
    }
}

/// What one orbital is built from: its components and their signed total.
struct OrbitalComposition {
    var components: [OrbitalComponent]
    /// The sum of every component, before the display floor dropped the small
    /// ones.  It is 100 for a correct wavefunction, because ``C^T S C = I``
    /// makes the per-AO Mulliken populations of any orbital sum to one, so a
    /// value away from 100 is a self-check on the density.
    var total: Double
    /// True when this orbital holds core electrons, so the viewer's valence
    /// option hides it.  Classified by the engine, which has the coefficients;
    /// a payload written before the field existed reads as not core, which
    /// shows the orbital rather than hiding one on a guess.
    var isCore: Bool

    init(_ json: JSONObject) {
        components = json.objects("components").map(OrbitalComponent.init)
        total = json.number("total") ?? 0
        isCore = json.value("isCore") as Bool? ?? false
    }

    /// ``O1 p 58%`` style label, strongest component first.
    var summary: String {
        components.map { component in
            "\(component.element)\(component.atom + 1) \(component.angular) "
                + String(format: "%.0f%%", component.percent)
        }.joined(separator: "  ")
    }

    /// The leading component, as a short label for a compact list row.
    ///
    /// Components arrive strongest first, so this is the contribution that
    /// identifies the orbital.  A component the display floor dropped is not
    /// present, which is the point: the label names what the orbital is mostly
    /// made of rather than listing everything it touches.
    var dominant: String? {
        guard let first = components.first else { return nil }
        return "\(first.element)\(first.atom + 1) \(first.angular)"
    }

    /// The leading component's share, for the same compact row.
    var dominantPercent: Double? { components.first?.percent }
}

/// Every orbital's composition, in the energy ladder's own order.
struct OrbitalCompositions {
    var orbitals: [OrbitalComposition]
    /// The percentage below which a component is left out of the list.
    var threshold: Double
    /// The ladder indices of the valence orbitals, and of the core ones.
    ///
    /// These are indices into the full ladder, not into a filtered copy, so a
    /// button built from one still addresses the orbital it names.  The
    /// complement is derived from ``orbitals`` when the engine did not send a
    /// list, which keeps an older payload working.
    var valenceOrbitals: [Int]
    var coreOrbitals: [Int]

    init(_ json: JSONObject) {
        let parsed = json.objects("orbitals").map(OrbitalComposition.init)
        orbitals = parsed
        threshold = json.number("threshold") ?? 0
        // ``integers`` returns an empty array for a missing key, so an absent
        // list is recognised by being empty and the complement is derived from
        // the per-orbital flags instead.  The flags are read through the local
        // copy because a closure over a stored property would capture ``self``
        // before it is fully initialised.
        let sent = json.integers("valenceOrbitals")
        let sentCore = json.integers("coreOrbitals")
        valenceOrbitals = sent.isEmpty
            ? parsed.indices.filter { !parsed[$0].isCore }
            : sent
        coreOrbitals = sentCore.isEmpty
            ? parsed.indices.filter { parsed[$0].isCore }
            : sentCore
    }

    /// The composition of one orbital, or ``nil`` when the payload is short.
    func composition(of index: Int) -> OrbitalComposition? {
        guard index >= 0, index < orbitals.count else { return nil }
        return orbitals[index]
    }

    /// The ladder indices to offer, given whether the core is to be shown.
    ///
    /// An empty valence list means the engine could not classify the orbitals,
    /// so the unfiltered list is returned rather than no buttons at all: a
    /// filter that hides everything reads as a broken run.
    func indices(showingCore: Bool) -> [Int] {
        if showingCore || valenceOrbitals.isEmpty { return Array(orbitals.indices) }
        return valenceOrbitals
    }
}

/// The isosurface of one orbital, both phases, for the 3D viewer.
///
/// This is the familiar orbital picture: the molecule with a translucent
/// envelope around each lobe. The two phases are separate meshes because an
/// orbital is signed and the two lobes are drawn in contrasting colours.
///
/// ``source`` records what was drawn, which is either a canonical molecular
/// orbital (``"mo"``) or one of the intrinsic localisations, so the viewer can
/// label the picture and reload the same thing when the isovalue changes.
struct OrbitalSurface {
    var source: String
    var index: Int
    var label: String
    var orbitalEnergy: Double
    var occupation: Double
    var nBasis: Int
    var pointsPerAxis: Int
    /// The absolute amplitude the envelope was drawn at, and the fraction of
    /// the peak it came from.
    var isovalue: Double
    var isovalueFraction: Double
    var peak: Double
    /// True when the sampling box was too small to contain the envelope, so the
    /// surface is cut off by the grid rather than closed by the orbital itself.
    var clipped: Bool
    var positive: OrbitalPhase
    var negative: OrbitalPhase
    /// What the drawn orbital is made of.  Carried on the surface rather than
    /// read from the run payload because a localised orbital is not one of the
    /// canonical orbitals that payload describes.
    var composition: OrbitalComposition?
    /// Whether the drawn orbital is core, and which orbitals of this same
    /// source are valence.
    ///
    /// The valence list is here because a localised source's columns come out
    /// of a rotation rather than out of the SCF, so the run payload -- which
    /// describes the canonical ladder -- cannot answer for them.  Indices are
    /// into that source's own orbital list.
    var isCore: Bool
    var valenceOrbitals: [Int]
    /// Wall-clock time the engine reported for the surface, in milliseconds.
    var wallTimeMs: Double

    init(_ json: JSONObject) {
        source = json.value("source") ?? "mo"
        index = json.integer("index") ?? 0
        label = json.value("label") ?? "MO"
        orbitalEnergy = json.number("orbitalEnergy") ?? 0
        occupation = json.number("occupation") ?? 0
        nBasis = json.integer("nBasis") ?? 0
        pointsPerAxis = json.integer("pointsPerAxis") ?? 0
        isovalue = json.number("isovalue") ?? 0
        isovalueFraction = json.number("isovalueFraction") ?? 0
        peak = json.number("peak") ?? 0
        clipped = json.value("clipped") as Bool? ?? false
        positive = OrbitalPhase(json.object("positive") ?? JSONObject([:]))
        negative = OrbitalPhase(json.object("negative") ?? JSONObject([:]))
        composition = json.object("composition").map(OrbitalComposition.init)
        isCore = json.value("isCore") as Bool? ?? false
        valenceOrbitals = json.integers("valenceOrbitals")
        wallTimeMs = json.number("wallTimeMs") ?? 0
    }

    var triangleCount: Int { positive.triangleCount + negative.triangleCount }
    var isOccupied: Bool { occupation > 0.5 }
    /// Whether either lobe produced any geometry.
    var hasGeometry: Bool { !positive.isEmpty || !negative.isEmpty }
}

/// One atom's share of the density surface, for the colour legend.
///
/// ``color`` comes from the engine's CPK palette, so the surface and the
/// ball-and-stick atoms it wraps agree about which colour means which element.
struct DensityAtom: Identifiable, Hashable {
    var index: Int
    var element: String
    /// Hex string such as ``#ff0d0d``.
    var colorHex: String
    /// The electron density at this atom's own nucleus, in electrons per cubic
    /// Bohr, from this atom's electrons alone.
    var nucleusDensity: Double

    var id: Int { index }

    init(_ json: JSONObject) {
        index = json.integer("index") ?? 0
        element = json.value("element") as String? ?? "?"
        colorHex = json.value("color") as String? ?? "#808080"
        nucleusDensity = json.number("nucleusDensity") ?? 0
    }
}

/// The total electron density as one surface, coloured by the density each
/// atom contributes at its own nucleus.
///
/// The picture is a single closed surface wrapping the molecule, not a set of
/// nested shells.  Every vertex carries the density it is coloured by, already
/// blended from the atoms' nuclear densities, so the renderer colours the
/// surface without knowing anything about the chemistry; ``densityRange`` is
/// the span of those values on this surface, which is what the ramp is scaled
/// to.
struct DensitySurface {
    var method: String
    var energy: Double
    var wallTimeMs: Double
    var nElectrons: Int
    var nBasis: Int
    /// The largest density on the sampled box, in electrons per cubic Bohr.
    var peak: Double
    /// The absolute contour the surface was drawn at, in electrons per cubic
    /// Bohr.
    var level: Double
    /// The resolution asked for, and the one actually used once the box grew.
    var pointsPerAxis: Int
    var gridPointsPerAxis: Int
    /// The coarsest of the three axis steps, in ångström.
    var gridStep: Double
    var gridOrigin: [Double]
    /// True when the sampling box was too small to contain the surface, so it
    /// is cut off by the box rather than closed by the field.
    var clipped: Bool
    /// The atoms the surface can be coloured by, in engine order.
    var atoms: [DensityAtom]
    /// The mesh, in absolute ångström.
    var mesh: OrbitalPhase
    /// One entry per vertex: the density that vertex is coloured by, in
    /// electrons per cubic Bohr, blended from the atoms' nuclear densities.
    var vertexDensity: [Double]
    /// The lowest and highest vertex density on this surface, ``[low, high]``,
    /// which the ramp is scaled to.
    var densityRange: [Double]
    /// One entry per vertex: the molecular electrostatic potential (MEP/ESP)
    /// in Hartree/e at that vertex on the density isosurface.
    var vertexPotential: [Double]
    /// The lowest and highest MEP on this surface, ``[low, high]``, in Ha/e.
    var potentialRange: [Double]

    init(_ json: JSONObject) {
        method = json.value("method") ?? ""
        energy = json.number("energy") ?? 0
        wallTimeMs = json.number("wallTimeMs") ?? 0
        nElectrons = json.integer("nElectrons") ?? 0
        nBasis = json.integer("nBasis") ?? 0
        peak = json.number("peak") ?? 0
        level = json.number("level") ?? 0
        pointsPerAxis = json.integer("pointsPerAxis") ?? 0
        gridPointsPerAxis = json.integer("gridPointsPerAxis") ?? 0
        gridStep = json.number("gridStep") ?? 0
        gridOrigin = json.doubles("gridOrigin")
        clipped = json.value("clipped") as Bool? ?? false
        atoms = json.objects("atoms").map(DensityAtom.init)
        mesh = OrbitalPhase(json)
        vertexDensity = json.doubles("vertexDensity")
        densityRange = json.doubles("densityRange")
        vertexPotential = json.doubles("vertexPotential")
        potentialRange = json.doubles("potentialRange")
    }

    var triangleCount: Int { mesh.triangleCount }
    var hasGeometry: Bool { !mesh.isEmpty }

    /// The density vertex ``index`` is coloured by, or nil when the payload
    /// does not cover it.
    ///
    /// Guarded rather than indexed directly: the array comes from the same
    /// payload as the mesh, and a truncated one must degrade to the ramp's cool
    /// end instead of reading out of bounds.
    func density(at vertex: Int) -> Double? {
        guard vertex >= 0, vertex < vertexDensity.count else { return nil }
        return vertexDensity[vertex]
    }

    /// The ramp position for vertex ``index``, 0 at the densest end.
    ///
    /// Scaled to this surface's own range, so the contrast the ramp shows is
    /// the one between the atoms of this molecule.  A vertex the payload does
    /// not reach takes the cool end, matching the missing-data behaviour of the
    /// rest of the model.
    func rampPosition(at vertex: Int) -> Double {
        guard let value = density(at: vertex), densityRange.count == 2 else { return 1 }
        return DensityPalette.position(of: value, low: densityRange[0], high: densityRange[1])
    }

    var hasPotential: Bool {
        vertexPotential.count == mesh.vertices.count && potentialRange.count == 2
    }

    func potential(at vertex: Int) -> Double? {
        guard vertex >= 0, vertex < vertexPotential.count else { return nil }
        return vertexPotential[vertex]
    }

    func mepPosition(at vertex: Int) -> Double {
        guard let value = potential(at: vertex), potentialRange.count == 2 else { return 0.5 }
        return DensityPalette.mepPosition(of: value, low: potentialRange[0], high: potentialRange[1])
    }

    /// RGB vertex colour: uses PySCF MEP/ESP when available, falling back to
    /// nuclear-density colouring for older cached payloads.
    func vertexColour(at vertex: Int) -> (red: Double, green: Double, blue: Double) {
        if hasPotential {
            return DensityPalette.mepColour(at: mepPosition(at: vertex))
        }
        return DensityPalette.colour(at: rampPosition(at: vertex))
    }

    /// The atoms ordered by how much density they carry at their nucleus,
    /// densest first, for the legend.
    var atomsByNuclearDensity: [DensityAtom] {
        atoms.sorted { $0.nucleusDensity > $1.nucleusDensity }
    }
}

/// The shared result shape returned by scf/dft/mp2/ccsd.
struct ScfResult {
    var method: String
    var energy: Double
    var converged: Bool
    var cycles: Int
    var nElectrons: Int
    var nBasis: Int
    var nAlpha: Int
    var nBeta: Int
    /// One per occupied orbital, which is half the electron count only for a
    /// closed shell; the viewer's localised-orbital buttons come from this.
    var nLocalizedOrbitals: Int
    var homo: Double?
    var lumo: Double?
    var gap: Double?
    var orbitalEnergies: [Double]
    var occupations: [Double]
    var dipole: Dipole
    var mulliken: MullikenAnalysis
    var npa: NaturalPopulationAnalysis?
    var naturalOrbitals: NaturalOrbitals?
    var localizedOrbitals: LocalizedOrbitals?
    /// Intrinsic localisation (Pipek-Mezey, Foster-Boys, ER), when requested.
    var localization: LocalizationResult?
    var mayer: MayerAnalysis?
    var wiberg: WibergAnalysis?
    var lowdin: [AtomCharge]
    var nuclearRepulsion: Double?
    var spinSquared: Double?
    var alphaOrbitalEnergies: [Double]
    var betaOrbitalEnergies: [Double]
    var alphaOccupations: [Double]
    var betaOccupations: [Double]
    var wallTimeMs: Double
    var log: String
    var correlationEnergy: Double?
    var scfEnergy: Double?
    var grid: DensityGrid?
    var moCoefficients: [[Double]]?
    /// What each orbital in the ladder is built from, when the run carried the
    /// population analysis.  ``nil`` for a payload that skipped it.
    var orbitalCompositions: OrbitalCompositions?
    /// The periodic cell this run was done in, or `nil` for a molecule.
    ///
    /// `periodic` is the engine's own flag and is what the views key off, rather
    /// than testing `cell != nil`: the two are set together today, but the flag
    /// is the statement and the cell is the data.
    var periodic: Bool
    var cell: CellDescription?
    var solvent: SolventSummary?
    /// Set when a population analysis is deliberately not computed for a cell,
    /// so the panel can say why rather than showing zeroes.
    var populationUnavailable: String?

    /// The mean-field method that produced this result, without the basis.
    ///
    /// The engine reports ``method`` as `METHOD/BASIS` -- `RKS/sto-3g`,
    /// `MP2(RHF)/sto-3g` -- so the leading token is what a follow-up calculation
    /// has to be given. The E(2) analysis re-runs the mean field, and handing it
    /// the whole string is rejected as an unsupported method.
    ///
    /// A post-Hartree-Fock method names its reference in parentheses, and that
    /// inner name is the mean field to repeat. A spin-polarised run of a
    /// restricted method has to ask for the unrestricted driver, since the
    /// restricted one ignores the spin.
    func referenceMethod(spin: Int) -> String {
        let head = method.split(separator: "/").first.map(String.init) ?? method
        if let open = head.firstIndex(of: "("),
           let close = head.firstIndex(of: ")"), open < close {
            return head[head.index(after: open)..<close].uppercased()
        }
        let base = head.uppercased()
        if spin > 0 {
            if base == "RKS" { return "UKS" }
            if base == "RHF" { return "ROHF" }
        }
        return base
    }

    /// The engine's response, verbatim.
    ///
    /// Kept so a finished run can be written to history without re-encoding the
    /// typed fields, which would silently drop any field the model does not
    /// name -- including ones added to the engine after this file was written.
    var json: JSONObject

    init(_ json: JSONObject) {
        self.json = json
        method = json.value("method") as String? ?? ""
        energy = json.number("energy") ?? 0
        converged = json.value("converged") as Bool? ?? false
        cycles = json.integer("cycles") ?? 0
        nElectrons = json.integer("nElectrons") ?? 0
        nBasis = json.integer("nBasis") ?? 0
        nAlpha = json.integer("nAlpha") ?? 0
        nBeta = json.integer("nBeta") ?? 0
        // Older payloads predate the field; fall back to the closed-shell count.
        nLocalizedOrbitals = json.integer("nLocalizedOrbitals") ?? (nElectrons / 2)
        homo = json.number("homo")
        lumo = json.number("lumo")
        gap = json.number("gap")
        orbitalEnergies = json.doubles("orbitalEnergies")
        occupations = json.doubles("occupations")
        dipole = Dipole(json.object("dipole") ?? JSONObject([:]))
        mulliken = MullikenAnalysis(json.object("mulliken") ?? JSONObject([:]))
        npa = json.object("npa").map(NaturalPopulationAnalysis.init)
        naturalOrbitals = json.object("naturalOrbitals").map(NaturalOrbitals.init)
        localizedOrbitals = json.object("localizedOrbitals").map(LocalizedOrbitals.init)
        localization = json.object("localization").map(LocalizationResult.init)
        mayer = json.object("mayer").map(MayerAnalysis.init)
        wiberg = json.object("wiberg").map(WibergAnalysis.init)
        lowdin = json.object("lowdin")?.objects("perAtom").map(AtomCharge.init) ?? []
        nuclearRepulsion = json.number("nuclearRepulsion")
        spinSquared = json.number("spinSquared")
        alphaOrbitalEnergies = json.doubles("alphaOrbitalEnergies")
        betaOrbitalEnergies = json.doubles("betaOrbitalEnergies")
        alphaOccupations = json.doubles("alphaOccupations")
        betaOccupations = json.doubles("betaOccupations")
        wallTimeMs = json.number("wallTimeMs") ?? 0
        log = json.value("log") as String? ?? ""
        correlationEnergy = json.number("correlationEnergy")
        scfEnergy = json.number("scfEnergy")
        grid = json.object("grid").map(DensityGrid.init)
        moCoefficients = (json.raw["moCoefficients"] as? [[Any]])?
            .map { $0.compactMap { ($0 as? NSNumber)?.doubleValue } }
        orbitalCompositions = json.object("orbitalCompositions")
            .map(OrbitalCompositions.init)
        periodic = json.value("periodic") as Bool? ?? false
        cell = json.object("cell").map(CellDescription.init)
        solvent = json.object("solvent").map(SolventSummary.init)
        populationUnavailable = json.value("populationUnavailable") as String?
    }
}

struct ScanPoint: Identifiable, Hashable {
    var r: Double
    var energy: Double?
    var error: String?

    var id: Double { r }

    init(_ json: JSONObject) {
        r = json.number("r") ?? 0
        energy = json.number("energy")
        error = json.value("error") as String?
    }
}

struct BondScanResult {
    var i: Int
    var j: Int
    var label: String
    var points: [ScanPoint]
    var minimumR: Double?
    var minimumEnergy: Double?

    /// The engine's response, verbatim. See ``ScfResult/json``.
    var json: JSONObject

    init(_ json: JSONObject) {
        self.json = json
        i = json.integer("i") ?? 0
        j = json.integer("j") ?? 0
        label = json.value("label") as String? ?? ""
        points = json.objects("points").map(ScanPoint.init)
        if let minimum = json.object("minimum") {
            minimumR = minimum.number("r")
            minimumEnergy = minimum.number("energy")
        }
    }
}

// MARK: - Geometry optimisation

/// One relaxation step: the energy and gradient norm after that step.
struct OptimisationStep: Identifiable, Hashable {
    var step: Int
    var energy: Double
    var maxGrad: Double
    var rmsGrad: Double
    var deltaE: Double?

    var id: Int { step }

    init(_ json: JSONObject) {
        step = json.integer("step") ?? 0
        energy = json.number("energy") ?? 0
        maxGrad = json.number("maxGrad") ?? 0
        rmsGrad = json.number("rmsGrad") ?? 0
        deltaE = json.number("deltaE")
    }
}

/// Result of relaxing a molecular geometry.
struct OptimisationResult {
    var method: String
    var functional: String?
    var converged: Bool
    var message: String
    var steps: Int
    var maxSteps: Int
    var wallTimeMs: Double
    var energy: Double
    var maxGradient: Double
    var rmsGradient: Double
    var convTolGrad: Double
    var gridLevel: Int?
    var relaxGridLevel: Int?
    var initialAtoms: String
    var optimisedAtoms: String
    var geometry: GeometryDescription
    var trajectory: [OptimisationStep]
    var log: String
    var periodic: Bool
    var cell: CellDescription?
    var solvent: SolventSummary?
    var gradientMethod: String?

    /// The engine's response, verbatim. See ``ScfResult/json``.
    var json: JSONObject

    /// The optimised structure in the form the builder's atom field expects,
    /// so the user can copy it straight back into the editor.
    var coordinates: String { optimisedAtoms }

    init(_ json: JSONObject) {
        self.json = json
        method = json.value("method") as String? ?? ""
        functional = json.value("functional") as String?
        converged = json.value("converged") as Bool? ?? false
        message = json.value("message") as String? ?? ""
        steps = json.integer("steps") ?? 0
        maxSteps = json.integer("maxSteps") ?? 0
        wallTimeMs = json.number("wallTimeMs") ?? 0
        energy = json.number("energy") ?? 0
        maxGradient = json.number("maxGradient") ?? 0
        rmsGradient = json.number("rmsGradient") ?? 0
        convTolGrad = json.number("convTolGrad") ?? 0
        gridLevel = json.integer("gridLevel")
        relaxGridLevel = json.integer("relaxGridLevel")
        initialAtoms = json.value("initialAtoms") as String? ?? ""
        optimisedAtoms = json.value("optimisedAtoms") as String? ?? ""
        geometry = GeometryDescription(json.object("geometry") ?? JSONObject([:]))
        trajectory = json.objects("trajectory").map(OptimisationStep.init)
        log = json.value("log") as String? ?? ""
        periodic = json.value("periodic") as Bool? ?? false
        cell = json.object("cell").map(CellDescription.init)
        solvent = json.object("solvent").map(SolventSummary.init)
        gradientMethod = json.value("gradientMethod") as String?
    }
}


// MARK: - Periodic cells

/// The periodic cell a calculation was run in.
///
/// Only the vectors and their derived lengths and angles are shown; the point of
/// carrying the whole block is that a cell that was *stated* as a dimension is
/// distinguishable from one that was inferred, which ``dimensionStated`` records.
struct CellDescription: Hashable {
    var dimension: Int
    /// The three lattice vectors, in ångström.
    var lattice: [[Double]]
    var a: Double
    var b: Double
    var c: Double
    var alpha: Double
    var beta: Double
    var gamma: Double
    var volume: Double
    /// The number of k-points the cell was sampled at.
    var nKpts: Int
    /// The Monkhorst-Pack mesh, one entry per periodic axis.
    var kmesh: [Int]
    /// Whether the request stated the dimension or the engine inferred it.
    var dimensionStated: Bool
    /// True during periodic geometry optimisation, where cell vectors stay fixed.
    var latticeFixed: Bool

    init(_ json: JSONObject) {
        dimension = json.integer("dimension") ?? 0
        lattice = (json.raw["lattice"] as? [[Any]])?
            .map { $0.compactMap { ($0 as? NSNumber)?.doubleValue } } ?? []
        a = json.number("a") ?? 0
        b = json.number("b") ?? 0
        c = json.number("c") ?? 0
        alpha = json.number("alpha") ?? 0
        beta = json.number("beta") ?? 0
        gamma = json.number("gamma") ?? 0
        volume = json.number("volume") ?? 0
        nKpts = json.integer("nKpts") ?? 1
        kmesh = json.integers("kmesh")
        dimensionStated = json.value("dimensionStated") as Bool? ?? false
        latticeFixed = json.value("latticeFixed") as Bool? ?? false
    }

    /// `5.43 × 5.43 × 5.43 Å, 90°/90°/90°`, the cell as a chemist reads it.
    var lengthsAndAngles: String {
        String(format: "%.3f × %.3f × %.3f Å, %.1f°/%.1f°/%.1f°",
               a, b, c, alpha, beta, gamma)
    }

    /// The k-point mesh, e.g. `2×2×2`.
    var kmeshText: String {
        kmesh.isEmpty ? "—" : kmesh.map(String.init).joined(separator: "×")
    }
}

// MARK: - Second-order perturbation energies

/// One donor-acceptor stabilisation from the E(2) analysis.
///
/// A negative ``energyKcal`` is stabilising, which is the usual sign for this
/// analysis: the interaction lowers the energy. The ``coupling`` is the Fock
/// matrix element between the two Lewis orbitals, so it is what the stabilisation
/// is actually built from, and it is reported so a suspiciously large energy can
/// be traced back to it.
struct PerturbationInteraction: Identifiable, Hashable {
    var donor: Int
    var acceptor: Int
    var donorLabel: String
    var acceptorLabel: String
    var donorNboLabel: String
    var acceptorNboLabel: String
    var donorType: String
    var acceptorType: String
    var energyKcal: Double
    var energyEv: Double
    var donorEnergy: Double
    var acceptorEnergy: Double
    var coupling: Double
    var gap: Double
    var gapEv: Double

    var id: String { "\(donor)->\(acceptor)" }

    init(_ json: JSONObject) {
        donor = json.integer("donor") ?? 0
        acceptor = json.integer("acceptor") ?? 0
        donorLabel = json.value("donorLabel") as String? ?? "?"
        acceptorLabel = json.value("acceptorLabel") as String? ?? "?"
        donorNboLabel = json.value("donorNboLabel") as String? ?? ""
        acceptorNboLabel = json.value("acceptorNboLabel") as String? ?? ""
        donorType = json.value("donorType") as String? ?? ""
        acceptorType = json.value("acceptorType") as String? ?? ""
        energyKcal = json.number("energyKcal") ?? 0
        energyEv = json.number("energyEv") ?? 0
        donorEnergy = json.number("donorEnergy") ?? 0
        acceptorEnergy = json.number("acceptorEnergy") ?? 0
        coupling = json.number("coupling") ?? 0
        gap = json.number("gap") ?? 0
        gapEv = json.number("gapEv") ?? 0
    }

    /// `O1 lone pair → O1-H3 antibond`, kept for legacy contract checks.
    var description: String {
        "\(donorLabel) \(PerturbationInteraction.readable(donorType)) → "
            + "\(acceptorLabel) \(PerturbationInteraction.readable(acceptorType))"
    }

    /// NBO-style display label, e.g. `n_π(O3) (α) → π*(N1–O2) (α)`.
    var nboDescription: String {
        if !donorNboLabel.isEmpty && !acceptorNboLabel.isEmpty {
            return "\(donorNboLabel) → \(acceptorNboLabel)"
        }
        return description
    }

    /// The engine's camel-case type names, spaced for display.
    static func readable(_ type: String) -> String {
        switch type {
        case "lonePair": return "lone pair"
        case "antiBonding": return "antibond"
        case "bonding": return "bond"
        case "rydberg": return "Rydberg"
        case "": return "orbital"
        default: return type
        }
    }
}

/// One Lewis orbital of the E(2) analysis, donor or acceptor.
struct PerturbationOrbital: Identifiable, Hashable {
    var index: Int
    var label: String
    var nboLabel: String
    var type: String
    var occupancy: Double
    var energy: Double

    var id: Int { index }

    init(_ json: JSONObject) {
        index = json.integer("index") ?? 0
        label = json.value("label") as String? ?? "?"
        nboLabel = json.value("nboLabel") as String? ?? ""
        type = json.value("type") as String? ?? ""
        occupancy = json.number("occupancy") ?? 0
        energy = json.number("energy") ?? 0
    }

    var isDonor: Bool { occupancy > 0.5 }
}

/// The E(2) result: every donor-acceptor stabilisation of the Lewis orbital set.
///
/// The total is the sum over *all* pairs, while ``interactions`` holds only those
/// above ``thresholdKcal`` and only up to the request's cap. ``interactionCount``
/// is the length of that list, not the number of pairs, so it cannot be used to
/// tell whether the list is complete; ``listIsComplete`` compares the sums.
struct PerturbationResult {
    var kind: String
    var method: String
    var energy: Double
    var donorCount: Int
    var acceptorCount: Int
    var interactionCount: Int
    var totalStabilization: Double
    var totalStabilizationKcal: Double
    var thresholdKcal: Double
    var analysisMethod: String
    var interactions: [PerturbationInteraction]
    var orbitals: [PerturbationOrbital]
    var wallTimeMs: Double

    /// The engine's response, verbatim. See ``ScfResult/json``.
    var json: JSONObject

    init(_ json: JSONObject) {
        self.json = json
        kind = json.value("kind") as String? ?? ""
        method = json.value("method") as String? ?? ""
        energy = json.number("energy") ?? 0
        donorCount = json.integer("donorCount") ?? 0
        acceptorCount = json.integer("acceptorCount") ?? 0
        interactionCount = json.integer("interactionCount") ?? 0
        totalStabilization = json.number("totalStabilization") ?? 0
        totalStabilizationKcal = json.number("totalStabilizationKcal") ?? 0
        thresholdKcal = json.number("thresholdKcal") ?? 0
        analysisMethod = json.value("analysisMethod") as String? ?? ""
        interactions = json.objects("interactions").map(PerturbationInteraction.init)
        orbitals = json.objects("orbitals").map(PerturbationOrbital.init)
        wallTimeMs = json.number("wallTimeMs") ?? 0
    }

    /// The strongest stabilisation listed, or nil when nothing crossed the
    /// threshold.
    var strongest: PerturbationInteraction? {
        interactions.min { $0.energyKcal < $1.energyKcal }
    }

    /// The sum of the listed rows, in kcal/mol.
    var listedStabilizationKcal: Double {
        interactions.reduce(0) { $0 + $1.energyKcal }
    }

    /// Whether the listed rows account for the whole total.
    ///
    /// The total sums *every* donor-acceptor pair; the list holds only those past
    /// the threshold, and only up to the request's cap. So the two differ
    /// whenever anything was filtered out, which is the normal case and is what
    /// the panel warns about. ``interactionCount`` cannot answer this: it is the
    /// length of the list, not the number of pairs.
    ///
    /// Compared with a tolerance because each row is rounded to six decimals.
    var listIsComplete: Bool {
        abs(listedStabilizationKcal - totalStabilizationKcal) < 1e-4
    }
}

/// Projected 2D coordinates of an atom for resonance Lewis diagrams.
struct ResonanceLayoutAtom: Identifiable {
    var id: Int { index }
    var index: Int
    var symbol: String
    var label: String
    var x: Double
    var y: Double
    var inSubsystem: Bool
    var formalCharge: Double

    init(_ json: JSONObject) {
        index = json.integer("index") ?? 0
        symbol = json.value("symbol") as String? ?? ""
        label = json.value("label") as String? ?? symbol
        x = json.number("x") ?? 0
        y = json.number("y") ?? 0
        inSubsystem = json.value("inSubsystem") as Bool? ?? false
        formalCharge = json.number("formalCharge") ?? 0
    }
}

/// An undirected pair of original atom indices (bond in a skeleton or resonance structure).
struct ResonanceBondPair: Hashable, Identifiable {
    var i: Int
    var j: Int
    var id: String { "\(min(i, j))-\(max(i, j))" }

    init(i: Int, j: Int) {
        self.i = min(i, j)
        self.j = max(i, j)
    }

    static func parseList(_ raw: Any?) -> [ResonanceBondPair] {
        guard let arr = raw as? [[Any]] else { return [] }
        return arr.compactMap { pair in
            guard pair.count >= 2,
                  let a = (pair[0] as? NSNumber)?.intValue ?? (pair[0] as? Int),
                  let b = (pair[1] as? NSNumber)?.intValue ?? (pair[1] as? Int)
            else { return nil }
            return ResonanceBondPair(i: a, j: b)
        }
    }
}

/// One Lewis resonance structure returned by EzReson WFRT.
struct ResonanceStructure: Identifiable {
    var id: Int { rank }
    var rank: Int
    var label: String
    var lonePairs: [Int]
    var radicals: [Int]
    var bonds: [ResonanceBondPair]
    var halfBonds: [ResonanceBondPair]
    var formalCharges: [Int: Int]
    var projection: Double
    var coefficient: Double
    var weight: Double
    var weightPercent: Double
    var weights: [String: Double]
    var relativeEnergyKcal: Double

    init(_ json: JSONObject) {
        rank = json.integer("rank") ?? 0
        label = json.value("label") as String? ?? ""
        lonePairs = json.integers("lonePairs")
        radicals = json.integers("radicals")
        bonds = ResonanceBondPair.parseList(json.raw["bonds"])
        halfBonds = ResonanceBondPair.parseList(json.raw["halfBonds"])
        var fc: [Int: Int] = [:]
        if let rawFC = json.raw["formalCharges"] as? [String: Any] {
            for (k, v) in rawFC {
                if let idx = Int(k), let q = (v as? NSNumber)?.intValue ?? (v as? Int), q != 0 {
                    fc[idx] = q
                }
            }
        }
        formalCharges = fc
        projection = json.number("projection") ?? 0
        coefficient = json.number("coefficient") ?? 0
        weight = json.number("weight") ?? 0
        weightPercent = json.number("weightPercent") ?? 0
        weights = json.doubleMap("weights")
        relativeEnergyKcal = json.number("relativeEnergyKcal") ?? 0
    }
}

/// One NRT-style resonance-weighted bond order derived from EzReson weights.
struct ResonanceBondOrder: Identifiable {
    var id: String { "\(i)-\(j)" }
    var i: Int
    var j: Int
    var label: String
    var resonanceOrder: Double
    var totalOrder: Double
    var bonded: Bool

    init(_ json: JSONObject) {
        i = json.integer("i") ?? 0
        j = json.integer("j") ?? 0
        label = json.value("label") as String? ?? ""
        resonanceOrder = json.number("resonanceOrder") ?? 0
        totalOrder = json.number("totalOrder") ?? 0
        bonded = json.value("bonded") as Bool? ?? false
    }
}

/// Wave Function-based Resonance Theory (EzReson) analysis result.
struct ResonanceResult {
    var mode: String
    var isPiSubsystem: Bool
    var isOpenShell: Bool
    var weightScheme: String
    var method: String
    var energy: Double
    var subsystemLabel: String
    var atomLabels: [String]
    var layoutAtoms: [ResonanceLayoutAtom]
    var skeletonBonds: [ResonanceBondPair]
    var electronCount: Int
    var pairCount: Int
    var totalEnumerated: Int
    var rumerExcluded: Int
    var activeCount: Int
    var overlapRank: Int
    var reproducibility: Double
    var reproducibilityPercent: Double
    var resonanceEnergyAu: Double
    var resonanceEnergyKcal: Double
    var analysisMethod: String
    var structures: [ResonanceStructure]
    var bondOrders: [ResonanceBondOrder]
    var wallTimeMs: Double

    var json: JSONObject

    init(_ json: JSONObject) {
        self.json = json
        mode = json.value("mode") as String? ?? "full"
        isPiSubsystem = json.value("isPiSubsystem") as Bool? ?? true
        isOpenShell = json.value("isOpenShell") as Bool? ?? false
        weightScheme = json.value("weightScheme") as String? ?? "p2wso"
        method = json.value("method") as String? ?? ""
        energy = json.number("energy") ?? 0
        subsystemLabel = json.value("subsystemLabel") as String? ?? ""
        atomLabels = json.strings("atomLabels")
        layoutAtoms = json.objects("layoutAtoms").map(ResonanceLayoutAtom.init)
        skeletonBonds = ResonanceBondPair.parseList(json.raw["skeletonBonds"])
        electronCount = json.integer("electronCount") ?? 0
        pairCount = json.integer("pairCount") ?? 0
        totalEnumerated = json.integer("totalEnumerated") ?? 0
        rumerExcluded = json.integer("rumerExcluded") ?? 0
        activeCount = json.integer("activeCount") ?? 0
        overlapRank = json.integer("overlapRank") ?? 0
        reproducibility = json.number("reproducibility") ?? 0
        reproducibilityPercent = json.number("reproducibilityPercent") ?? 0
        resonanceEnergyAu = json.number("resonanceEnergyAu") ?? 0
        resonanceEnergyKcal = json.number("resonanceEnergyKcal") ?? 0
        analysisMethod = json.value("analysisMethod") as String? ?? ""
        structures = json.objects("structures").map(ResonanceStructure.init)
        bondOrders = json.objects("bondOrders").map(ResonanceBondOrder.init)
        wallTimeMs = json.number("wallTimeMs") ?? 0
    }
}


// MARK: - Continuum solvation (ddCOSMO)

enum SolventChoice: String, CaseIterable, Identifiable {
    case gas = "gas"
    case water = "water"
    case dmso = "dmso"
    case dmf = "dmf"
    case acetonitrile = "acetonitrile"
    case methanol = "methanol"
    case ethanol = "ethanol"
    case acetone = "acetone"
    case dcm = "dcm"
    case thf = "thf"
    case chloroform = "chloroform"
    case diethylEther = "diethyl_ether"
    case toluene = "toluene"
    case hexane = "hexane"
    case solidNonpolar = "solid_nonpolar"
    case solidCrystal = "solid_crystal"
    case solidPolar = "solid_polar"
    case custom = "custom"

    var id: String { rawValue }

    var defaultEps: Double? {
        switch self {
        case .gas: return nil
        case .water: return 78.3553
        case .dmso: return 46.826
        case .dmf: return 37.219
        case .acetonitrile: return 35.688
        case .methanol: return 32.613
        case .ethanol: return 24.852
        case .acetone: return 20.493
        case .dcm: return 8.93
        case .thf: return 7.4257
        case .chloroform: return 4.7113
        case .diethylEther: return 4.2400
        case .toluene: return 2.3741
        case .hexane: return 1.8819
        case .solidNonpolar: return 2.3
        case .solidCrystal: return 4.0
        case .solidPolar: return 10.0
        case .custom: return nil
        }
    }

    var label: String {
        switch self {
        case .gas: return L("builder.solvent.gas")
        case .water: return L("builder.solvent.water")
        case .dmso: return L("builder.solvent.dmso")
        case .dmf: return L("builder.solvent.dmf")
        case .acetonitrile: return L("builder.solvent.acetonitrile")
        case .methanol: return L("builder.solvent.methanol")
        case .ethanol: return L("builder.solvent.ethanol")
        case .acetone: return L("builder.solvent.acetone")
        case .dcm: return L("builder.solvent.dcm")
        case .thf: return L("builder.solvent.thf")
        case .chloroform: return L("builder.solvent.chloroform")
        case .diethylEther: return L("builder.solvent.diethylEther")
        case .toluene: return L("builder.solvent.toluene")
        case .hexane: return L("builder.solvent.hexane")
        case .solidNonpolar: return L("builder.solvent.solidNonpolar")
        case .solidCrystal: return L("builder.solvent.solidCrystal")
        case .solidPolar: return L("builder.solvent.solidPolar")
        case .custom: return L("builder.solvent.custom")
        }
    }

    static func displayName(forKey key: String) -> String {
        if let choice = SolventChoice(rawValue: key) {
            return choice.label
        }
        return key
    }
}

struct SolventSummary: Hashable {
    var model: String
    var name: String
    var eps: Double
    var energy: Double

    init(_ json: JSONObject) {
        model = json.value("model") as String? ?? "ddCOSMO"
        name = json.value("name") as String? ?? "custom"
        eps = json.number("eps") ?? 1.0
        energy = json.number("energy") ?? 0.0
    }

    var energyKcal: Double { energy * 627.509474 }
}


// MARK: - IR & NMR Spectroscopy Results

struct IRMode: Identifiable, Hashable {
    var id: Int { index }
    let index: Int
    let frequencyCm1: Double
    let intensityKmMol: Double
    let bond: String
    let motion: String
    let bondOrder: Int
    let isSingleBond: Bool
    let assignmentEn: String
    let assignmentZh: String
    let atoms: [Int]
    let annotateOnChart: Bool
    let chartLabel: String

    init(_ raw: [String: Any]) {
        self.index = (raw["index"] as? NSNumber)?.intValue ?? 0
        self.frequencyCm1 = (raw["frequencyCm1"] as? NSNumber)?.doubleValue ?? 0
        self.intensityKmMol = (raw["intensityKmMol"] as? NSNumber)?.doubleValue ?? 0
        self.bond = raw["bond"] as? String ?? ""
        self.motion = raw["motion"] as? String ?? "stretch"
        self.bondOrder = (raw["bondOrder"] as? NSNumber)?.intValue ?? 1
        self.isSingleBond = (raw["isSingleBond"] as? NSNumber)?.boolValue ?? true
        self.assignmentEn = raw["assignmentEn"] as? String ?? ""
        self.assignmentZh = raw["assignmentZh"] as? String ?? ""
        self.atoms = (raw["atoms"] as? [NSNumber])?.map { $0.intValue } ?? []
        self.annotateOnChart = (raw["annotateOnChart"] as? NSNumber)?.boolValue ?? false
        self.chartLabel = raw["chartLabel"] as? String ?? ""
    }
}

enum IRQuality: String, CaseIterable, Identifiable {
    case fast = "fast"
    case precise = "precise"

    var id: String { rawValue }
}

struct IRProgressState: Equatable {
    let stage: String
    let fraction: Double
    let detailEn: String
    let detailZh: String

    var localizedDetail: String {
        let preferred = Locale.preferredLanguages.first ?? Locale.current.identifier
        return preferred.lowercased().hasPrefix("zh") ? detailZh : detailEn
    }
}

struct IRResult {
    init(_ json: JSONObject) { self.init(json.raw) }
    let json: JSONObject
    let method: String
    let energy: Double
    let wallTimeMs: Double
    let irQuality: String
    let scfCacheHit: Bool
    let imaginaryCount: Int
    let zpeHa: Double
    let fwhmCm1: Double
    let wavenumberMin: Double
    let wavenumberMax: Double
    let wavenumbers: [Double]
    let transmittance: [Double]
    let modes: [IRMode]
    let annotatedCount: Int

    init(_ raw: [String: Any]) {
        self.json = JSONObject(raw)
        self.method = raw["method"] as? String ?? ""
        self.energy = (raw["energy"] as? NSNumber)?.doubleValue ?? 0
        self.wallTimeMs = (raw["wallTimeMs"] as? NSNumber)?.doubleValue ?? 0
        self.irQuality = raw["irQuality"] as? String ?? "fast"
        self.scfCacheHit = (raw["scfCacheHit"] as? NSNumber)?.boolValue ?? false
        self.imaginaryCount = (raw["imaginaryCount"] as? NSNumber)?.intValue ?? 0
        self.zpeHa = (raw["zpeHa"] as? NSNumber)?.doubleValue ?? 0
        self.fwhmCm1 = (raw["fwhmCm1"] as? NSNumber)?.doubleValue ?? 24.0
        self.wavenumberMin = (raw["wavenumberMin"] as? NSNumber)?.doubleValue ?? 400.0
        self.wavenumberMax = (raw["wavenumberMax"] as? NSNumber)?.doubleValue ?? 4000.0
        let spec = raw["spectrum"] as? [String: Any] ?? [:]
        self.wavenumbers = (spec["wavenumbers"] as? [NSNumber])?.map { $0.doubleValue } ?? []
        self.transmittance = (spec["transmittance"] as? [NSNumber])?.map { $0.doubleValue } ?? []
        let rawModes = raw["modes"] as? [[String: Any]] ?? []
        self.modes = rawModes.map { IRMode($0) }
        self.annotatedCount = (raw["annotatedCount"] as? NSNumber)?.intValue ?? 0
    }
}

struct NMRPeak: Identifiable, Hashable {
    var id: Int { groupId }
    let groupId: Int
    let label: String
    let element: String
    let deltaPpm: Double
    let shieldingPpm: Double
    let integration: Int
    let multiplicity: String
    let jHz: Double
    let atomIndices: [Int]
    let environmentEn: String
    let environmentZh: String

    init(_ raw: [String: Any]) {
        self.groupId = (raw["groupId"] as? NSNumber)?.intValue ?? 0
        self.label = raw["label"] as? String ?? ""
        self.element = raw["element"] as? String ?? ""
        self.deltaPpm = (raw["deltaPpm"] as? NSNumber)?.doubleValue ?? 0
        self.shieldingPpm = (raw["shieldingPpm"] as? NSNumber)?.doubleValue ?? 0
        self.integration = (raw["integration"] as? NSNumber)?.intValue ?? 1
        self.multiplicity = raw["multiplicity"] as? String ?? "s"
        self.jHz = (raw["jHz"] as? NSNumber)?.doubleValue ?? 0
        self.atomIndices = (raw["atomIndices"] as? [NSNumber])?.map { $0.intValue } ?? []
        self.environmentEn = raw["environmentEn"] as? String ?? ""
        self.environmentZh = raw["environmentZh"] as? String ?? ""
    }
}

struct NMRSpectrumCurve {
    let ppmMin: Double
    let ppmMax: Double
    let ppm: [Double]
    let intensity: [Double]

    init(_ raw: [String: Any]) {
        self.ppmMin = (raw["ppmMin"] as? NSNumber)?.doubleValue ?? 0
        self.ppmMax = (raw["ppmMax"] as? NSNumber)?.doubleValue ?? 12
        self.ppm = (raw["ppm"] as? [NSNumber])?.map { $0.doubleValue } ?? []
        self.intensity = (raw["intensity"] as? [NSNumber])?.map { $0.doubleValue } ?? []
    }
}

struct NMRNucleusData {
    let available: Bool
    let peaks: [NMRPeak]
    let spectrum: NMRSpectrumCurve

    init(_ raw: [String: Any]) {
        self.available = (raw["available"] as? NSNumber)?.boolValue ?? false
        let rawPeaks = raw["peaks"] as? [[String: Any]] ?? []
        self.peaks = rawPeaks.map { NMRPeak($0) }
        self.spectrum = NMRSpectrumCurve(raw["spectrum"] as? [String: Any] ?? [:])
    }
}

struct NMRProtonTag: Identifiable, Hashable {
    var id: Int { groupId }
    let groupId: Int
    let label: String
    let deltaPpm: Double
    let integration: Int
    let multiplicity: String

    init(_ raw: [String: Any]) {
        self.groupId = (raw["groupId"] as? NSNumber)?.intValue ?? 0
        self.label = raw["label"] as? String ?? ""
        self.deltaPpm = (raw["deltaPpm"] as? NSNumber)?.doubleValue ?? 0
        self.integration = (raw["integration"] as? NSNumber)?.intValue ?? 1
        self.multiplicity = raw["multiplicity"] as? String ?? "s"
    }
}

struct NMRStructureAtom: Identifiable {
    var id: Int { index }
    let index: Int
    let symbol: String
    let displayLabel: String
    let implicitHCount: Int
    let heavyDegree: Int
    let x: Double
    let y: Double
    let deltaPpm: Double?
    let shieldingPpm: Double
    let groupId: Int?
    let protonLabels: [NMRProtonTag]

    init(_ raw: [String: Any]) {
        self.index = (raw["index"] as? NSNumber)?.intValue ?? 0
        self.symbol = raw["symbol"] as? String ?? ""
        self.displayLabel = raw["displayLabel"] as? String ?? self.symbol
        self.implicitHCount = (raw["implicitHCount"] as? NSNumber)?.intValue ?? 0
        self.heavyDegree = (raw["heavyDegree"] as? NSNumber)?.intValue ?? 0
        self.x = (raw["x"] as? NSNumber)?.doubleValue ?? 0
        self.y = (raw["y"] as? NSNumber)?.doubleValue ?? 0
        self.deltaPpm = (raw["deltaPpm"] as? NSNumber)?.doubleValue
        self.shieldingPpm = (raw["shieldingPpm"] as? NSNumber)?.doubleValue ?? 0
        self.groupId = (raw["groupId"] as? NSNumber)?.intValue
        let rawProtons = raw["protonLabels"] as? [[String: Any]] ?? []
        self.protonLabels = rawProtons.map { NMRProtonTag($0) }
    }
}

struct NMRStructureBond: Identifiable {
    var id: String { "\(a)-\(b)" }
    let a: Int
    let b: Int
    let order: Int
    let aromatic: Bool

    init(_ raw: [String: Any]) {
        self.a = (raw["a"] as? NSNumber)?.intValue ?? 0
        self.b = (raw["b"] as? NSNumber)?.intValue ?? 0
        self.order = (raw["order"] as? NSNumber)?.intValue ?? 1
        self.aromatic = (raw["aromatic"] as? NSNumber)?.boolValue ?? false
    }
}

struct NMRResult {
    init(_ json: JSONObject) { self.init(json.raw) }
    let json: JSONObject
    let method: String
    let energy: Double
    let wallTimeMs: Double
    let tmsHShielding: Double
    let tmsCShielding: Double
    let spectrometerMHz: Double
    let proton: NMRNucleusData
    let carbon: NMRNucleusData
    let isSkeletal2D: Bool
    let structureAtoms: [NMRStructureAtom]
    let structureBonds: [NMRStructureBond]

    init(_ raw: [String: Any]) {
        self.json = JSONObject(raw)
        self.method = raw["method"] as? String ?? ""
        self.energy = (raw["energy"] as? NSNumber)?.doubleValue ?? 0
        self.wallTimeMs = (raw["wallTimeMs"] as? NSNumber)?.doubleValue ?? 0
        let tms = raw["tmsReference"] as? [String: Any] ?? [:]
        self.tmsHShielding = (tms["hShieldingPpm"] as? NSNumber)?.doubleValue ?? 31.8
        self.tmsCShielding = (tms["cShieldingPpm"] as? NSNumber)?.doubleValue ?? 190.0
        self.spectrometerMHz = (raw["spectrometerMHz"] as? NSNumber)?.doubleValue ?? 400.0
        self.proton = NMRNucleusData(raw["proton"] as? [String: Any] ?? [:])
        self.carbon = NMRNucleusData(raw["carbon"] as? [String: Any] ?? [:])
        let s2d = raw["structure2D"] as? [String: Any] ?? [:]
        let rawAtoms = s2d["atoms"] as? [[String: Any]] ?? []
        let rawBonds = s2d["bonds"] as? [[String: Any]] ?? []
        self.isSkeletal2D = (s2d["isSkeletal"] as? NSNumber)?.boolValue ?? false
        self.structureAtoms = rawAtoms.map { NMRStructureAtom($0) }
        self.structureBonds = rawBonds.map { NMRStructureBond($0) }
    }
}
