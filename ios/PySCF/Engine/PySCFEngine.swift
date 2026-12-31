// PySCFEngine.swift
//
// Typed façade over the JSON-RPC bridge.  Every method encodes one request,
// hands it to ``PythonBridge``, and decodes the response into the model types.
//
// Calls are blocking (the embedded interpreter is synchronous), so the async
// wrappers hop onto a background queue and resume the caller on the main actor.

import Foundation

/// Identifies one request/response pair.
private final class RequestID {
    private var counter = 0
    func next() -> Int {
        counter += 1
        return counter
    }
}

struct PySCFEngine {

    private static let ids = RequestID()

    private let bridge: PythonBridge

    init(bridge: PythonBridge = .shared) {
        self.bridge = bridge
    }

    // MARK: - Request plumbing

    /// Sends a request and returns the decoded ``result`` object.
    func call(_ method: String, _ params: [String: Any] = [:]) throws -> JSONObject {
        let request: [String: Any] = [
            "jsonrpc": "2.0",
            "id": Self.ids.next(),
            "method": method,
            "params": params,
        ]
        guard let data = try? JSONSerialization.data(withJSONObject: request),
              let json = String(data: data, encoding: .utf8)
        else {
            throw RPCError.transport("could not encode the request for '\(method)'")
        }

        let response: String
        do {
            response = try bridge.call(json)
        } catch {
            throw RPCError.transport(error.localizedDescription)
        }

        switch try RPCResponse.decode(response) {
        case .result(let object):
            return object
        case .failure(let error):
            throw error
        }
    }

    /// Runs a blocking call off the main actor.
    func run<T>(_ body: @escaping () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    continuation.resume(returning: try body())
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    // MARK: - Endpoints

    func capabilities() async throws -> Capabilities {
        try await run { Capabilities(try call("capabilities")) }
    }

    func status() async throws -> EngineStatus {
        try await run { EngineStatus(try call("status")) }
    }

    /// Fetches the interpreter report described by ``engine.diagnostics``.
    func diagnostics() async throws -> JSONObject {
        try await run { try call("diagnostics") }
    }

    /// Runs the OpenMP canary and returns its report.
    ///
    /// This is the one check that tells "libomp loaded" apart from "libomp can
    /// start worker threads", so it is exposed separately from
    /// ``diagnostics()`` rather than folded into it.
    func openmp() async throws -> JSONObject {
        try await run { try call("openmp") }
    }

    /// Reads the current OpenMP thread setting.
    func threads() async throws -> ThreadSetting {
        try await run { ThreadSetting(try call("threads")) }
    }

    /// Sets the OpenMP thread count, or restores the default when ``n`` is nil.
    ///
    /// The runtime applies this on its next parallel region, so a calculation
    /// already in flight keeps the count it started with.
    func setThreads(_ n: Int?) async throws -> ThreadSetting {
        try await run { ThreadSetting(try call("threads", ["threads": n ?? 0])) }
    }

    func elements() async throws -> [Element] {
        try await run { try call("elements").objects("elements").map(Element.init) }
    }

    func presets() async throws -> PresetCatalog {
        try await run { PresetCatalog(try call("presets")) }
    }

    func geometry(atoms: String) async throws -> GeometryDescription {
        try await run { GeometryDescription(try call("geometry", ["atoms": atoms])) }
    }

    /// Runs SCF/DFT.
    ///
    /// - Parameters:
    ///   - include: Extra payloads to request, e.g. ``["grid", "mo"]``.
    ///   - lattice: Three lattice vectors as row vectors, in ``latticeUnit``.
    ///     Supplying one makes the run periodic; atoms stay in Cartesian
    ///     ångström coordinates inside the cell.  `nil` runs a molecule.
    ///   - dimension: How many of the three axes repeat: 3 for a bulk crystal
    ///     or 2 for a slab (with a non-zero vacuum vector along c).  Left unset,
    ///     the engine defaults to 3.
    ///   - kmesh: Monkhorst-Pack sampling per periodic axis, e.g. ``[2, 2, 2]``.
    static func attachSolvent(_ params: inout [String: Any], solvent: String?, solventEps: Double?) {
        guard let sol = solvent, !sol.isEmpty, sol != "gas" else { return }
        params["solvent"] = sol
        if let eps = solventEps, eps > 1.0 {
            params["solventEps"] = eps
        }
    }

    func scf(
        atoms: String,
        method: String = "RHF",
        basis: String = "sto-3g",
        xc: String = "b3lyp",
        charge: Int = 0,
        spin: Int = 0,
        include: [String] = [],
        lattice: [[Double]]? = nil,
        latticeUnit: String = "Angstrom",
        dimension: Int? = nil,
        kmesh: [Int]? = nil,
        solvent: String? = nil,
        solventEps: Double? = nil
    ) async throws -> ScfResult {
        try await run {
            ScfResult(try call("scf", Self.scfParams(
                atoms: atoms, method: method, basis: basis, xc: xc,
                charge: charge, spin: spin, include: include,
                lattice: lattice, latticeUnit: latticeUnit,
                dimension: dimension, kmesh: kmesh,
                solvent: solvent, solventEps: solventEps)))
        }
    }

    /// Builds an SCF/DFT request, adding the cell fields only when a lattice is
    /// given.
    ///
    /// The cell keys are omitted rather than sent as nulls: the engine decides
    /// "periodic" from the presence of a lattice, and a present-but-empty key
    /// would be a different request.
    static func scfParams(
        atoms: String,
        method: String,
        basis: String,
        xc: String,
        charge: Int,
        spin: Int,
        include: [String],
        lattice: [[Double]]?,
        latticeUnit: String,
        dimension: Int?,
        kmesh: [Int]?,
        solvent: String? = nil,
        solventEps: Double? = nil
    ) -> [String: Any] {
        var params: [String: Any] = [
            "atoms": atoms,
            "method": method,
            "basis": basis,
            "xc": xc,
            "charge": charge,
            "spin": spin,
            "include": include,
        ]
        if let latticeVectors = lattice {
            params["lattice"] = latticeVectors
            params["latticeUnit"] = latticeUnit
            if let dim = dimension { params["dimension"] = dim }
            if let mesh = kmesh { params["kmesh"] = mesh }
        } else {
            attachSolvent(&params, solvent: solvent, solventEps: solventEps)
        }
        return params
    }

    /// Runs DFT.
    ///
    /// A spin-polarised calculation needs the unrestricted driver, so ``method``
    /// defaults to nil and is then chosen from ``spin``. Sending ``spin > 0`` to
    /// the restricted driver does not produce a spin-polarised answer: the
    /// density stays closed-shell and the spin setting is quietly ignored.
    func dft(
        atoms: String,
        functional: String = "b3lyp",
        basis: String = "sto-3g",
        charge: Int = 0,
        spin: Int = 0,
        method: String? = nil,
        include: [String] = [],
        lattice: [[Double]]? = nil,
        latticeUnit: String = "Angstrom",
        dimension: Int? = nil,
        kmesh: [Int]? = nil,
        solvent: String? = nil,
        solventEps: Double? = nil
    ) async throws -> ScfResult {
        try await run {
            ScfResult(try call("dft", Self.scfParams(
                atoms: atoms,
                method: method ?? (spin > 0 ? "UKS" : "RKS"),
                basis: basis,
                xc: functional,
                charge: charge, spin: spin, include: include,
                lattice: lattice, latticeUnit: latticeUnit,
                dimension: dimension, kmesh: kmesh,
                solvent: solvent, solventEps: solventEps)))
        }
    }

    /// Evaluates the isosurface of one orbital, for the 3D viewer.
    ///
    /// ``source`` is ``"mo"`` for a canonical molecular orbital or one of the
    /// intrinsic localisation methods for a localised one; ``index`` counts
    /// from zero within that set.  ``isovalue`` is a fraction of the orbital's
    /// peak amplitude, so the same number gives a comparable envelope whatever
    /// the basis and the orbital's scale.
    func orbitalSurface(
        atoms: String,
        index: Int,
        source: String = "mo",
        method: String = "RHF",
        basis: String = "sto-3g",
        xc: String = "b3lyp",
        charge: Int = 0,
        spin: Int = 0,
        isovalue: Double = 0.05,
        pointsPerAxis: Int = 40,
        solvent: String? = nil,
        solventEps: Double? = nil
    ) async throws -> OrbitalSurface {
        try await run {
            var params: [String: Any] = [
                "atoms": atoms,
                "method": method,
                "basis": basis,
                "xc": xc,
                "charge": charge,
                "spin": spin,
                "index": index,
                "source": source,
                "isovalue": isovalue,
                "pointsPerAxis": pointsPerAxis,
            ]
            Self.attachSolvent(&params, solvent: solvent, solventEps: solventEps)
            return OrbitalSurface(try call("orbital_surface", params))
        }
    }

    /// Fetches the electron density as nested isosurfaces for the 3D viewer.
    ///
    /// Separate from ``scf(include:)``'s density cube: the cube is a flat voxel
    /// array the slice view renders, while this returns triangle meshes the
    /// scene draws.  A second round trip rather than a bigger payload, because
    /// the density picture is fetched when its screen is opened rather than on
    /// every run.
    func densitySurface(
        atoms: String,
        method: String = "RHF",
        basis: String = "sto-3g",
        xc: String = "b3lyp",
        charge: Int = 0,
        spin: Int = 0,
        level: Double = 0,
        pointsPerAxis: Int = 40,
        solvent: String? = nil,
        solventEps: Double? = nil
    ) async throws -> DensitySurface {
        try await run {
            var params: [String: Any] = [
                "atoms": atoms,
                "method": method,
                "basis": basis,
                "xc": xc,
                "charge": charge,
                "spin": spin,
                "pointsPerAxis": pointsPerAxis,
            ]
            if level > 0 { params["level"] = level }
            Self.attachSolvent(&params, solvent: solvent, solventEps: solventEps)
            return DensitySurface(try call("density_surface", params))
        }
    }

    /// Runs MP2 on top of the requested reference.
    ///
    /// ``charge`` and ``spin`` describe the molecule, not the correlation
    /// treatment, so they must reach the reference SCF the same way they do for
    /// a plain SCF run. They are separate from ``reference``, which selects the
    /// reference wavefunction (RHF/UHF/ROHF).
    func mp2(
        atoms: String,
        reference: String = "RHF",
        basis: String = "sto-3g",
        charge: Int = 0,
        spin: Int = 0,
        include: [String] = [],
        solvent: String? = nil,
        solventEps: Double? = nil
    ) async throws -> ScfResult {
        try await run {
            var params: [String: Any] = [
                "atoms": atoms,
                "reference": reference,
                "basis": basis,
                "charge": charge,
                "spin": spin,
                "include": include,
            ]
            Self.attachSolvent(&params, solvent: solvent, solventEps: solventEps)
            return ScfResult(try call("mp2", params))
        }
    }

    func ccsd(
        atoms: String,
        reference: String = "RHF",
        basis: String = "sto-3g",
        charge: Int = 0,
        spin: Int = 0,
        include: [String] = [],
        solvent: String? = nil,
        solventEps: Double? = nil
    ) async throws -> ScfResult {
        try await run {
            var params: [String: Any] = [
                "atoms": atoms,
                "reference": reference,
                "basis": basis,
                "charge": charge,
                "spin": spin,
                "include": include,
            ]
            Self.attachSolvent(&params, solvent: solvent, solventEps: solventEps)
            return ScfResult(try call("ccsd", params))
        }
    }

    /// Relaxes the molecular geometry with analytic gradients.
    ///
    /// Every basis set in ``Capabilities.basisSets`` is supported, because the
    /// gradient driver comes from the mean-field object itself.
    func optimise(
        atoms: String,
        method: String = "RKS",
        basis: String = "sto-3g",
        xc: String = "b3lyp",
        charge: Int = 0,
        spin: Int = 0,
        maxSteps: Int = 40,
        gridLevel: Int? = nil,
        relaxGridLevel: Int? = nil,
        densityFit: Bool? = nil,
        include: [String] = [],
        lattice: [[Double]]? = nil,
        latticeUnit: String = "Angstrom",
        dimension: Int? = nil,
        kmesh: [Int]? = nil,
        solvent: String? = nil,
        solventEps: Double? = nil
    ) async throws -> OptimisationResult {
        var payload: [String: Any] = [
            "atoms": atoms,
            "method": method,
            "basis": basis,
            "xc": xc,
            "charge": charge,
            "spin": spin,
            "maxSteps": maxSteps,
            "include": include,
        ]
        // Left out when nil so the engine keeps its own default, which is the
        // coarse relaxation grid plus a production-grid refinement.
        if let level = gridLevel { payload["gridLevel"] = level }
        if let relax = relaxGridLevel { payload["relaxGridLevel"] = relax }
        // Left out when nil so the engine decides from the molecule size: it
        // turns density fitting on only once the molecule is large enough to
        // pay for the auxiliary basis, and small molecules run faster without.
        if let fit = densityFit { payload["densityFit"] = fit }
        if let latticeVectors = lattice {
            payload["lattice"] = latticeVectors
            payload["latticeUnit"] = latticeUnit
            if let dim = dimension { payload["dimension"] = dim }
            if let mesh = kmesh { payload["kmesh"] = mesh }
        } else {
            Self.attachSolvent(&payload, solvent: solvent, solventEps: solventEps)
        }
        return try await run {
            OptimisationResult(try call("optimise", payload))
        }
    }

    func bondScan(
        atoms: String,
        i: Int,
        j: Int,
        method: String = "RHF",
        basis: String = "sto-3g",
        charge: Int = 0,
        spin: Int = 0,
        steps: Int = 10,
        start: Double = 0.6,
        stop: Double = 2.5,
        solvent: String? = nil,
        solventEps: Double? = nil
    ) async throws -> BondScanResult {
        try await run {
            var params: [String: Any] = [
                "atoms": atoms,
                "i": i,
                "j": j,
                "method": method,
                "basis": basis,
                "charge": charge,
                "spin": spin,
                "steps": steps,
                "start": start,
                "stop": stop,
            ]
            Self.attachSolvent(&params, solvent: solvent, solventEps: solventEps)
            return BondScanResult(try call("bond_scan", params))
        }
    }

    /// Second-order perturbation energies E(2) over the Lewis orbital set.
    ///
    /// ``kind`` selects the orbitals the analysis is built on: `"clpo"` for the
    /// chemist's orbitals, which keep lone pairs on their own atom, or `"lpo"`
    /// for the plain ones. The two give different numbers, so the choice is a
    /// parameter rather than a default the caller cannot see.
    ///
    /// ``thresholdKcal`` is the smallest stabilisation the returned list holds;
    /// the reported total covers every pair regardless, so summing the list is
    /// not the total.
    func perturbation(
        atoms: String,
        method: String = "RHF",
        basis: String = "sto-3g",
        xc: String = "b3lyp",
        charge: Int = 0,
        spin: Int = 0,
        kind: String = "clpo",
        thresholdKcal: Double = 0.05,
        maxInteractions: Int = 200,
        solvent: String? = nil,
        solventEps: Double? = nil
    ) async throws -> PerturbationResult {
        try await run {
            var params: [String: Any] = [
                "atoms": atoms,
                "method": method,
                "basis": basis,
                "xc": xc,
                "charge": charge,
                "spin": spin,
                "kind": kind,
                "thresholdKcal": thresholdKcal,
                "maxInteractions": maxInteractions,
            ]
            Self.attachSolvent(&params, solvent: solvent, solventEps: solventEps)
            return PerturbationResult(try call("e2", params))
        }
    }

    /// EzReson WFRT resonance analysis (wavefunction-based alternative to NRT).
    func resonance(
        atoms: String,
        method: String = "RHF",
        basis: String = "sto-3g",
        xc: String = "b3lyp",
        charge: Int = 0,
        spin: Int = 0,
        mode: String = "auto",
        weightScheme: String = "p2wso",
        maxStructures: Int = 25,
        solvent: String? = nil,
        solventEps: Double? = nil
    ) async throws -> ResonanceResult {
        try await run {
            var params: [String: Any] = [
                "atoms": atoms,
                "method": method,
                "basis": basis,
                "xc": xc,
                "charge": charge,
                "spin": spin,
                "mode": mode,
                "weightScheme": weightScheme,
                "maxStructures": maxStructures,
            ]
            Self.attachSolvent(&params, solvent: solvent, solventEps: solventEps)
            return ResonanceResult(try call("ezreson", params))
        }
    }


    /// First-principles harmonic IR frequencies & analytical intensities.
    func ir(
        atoms: String,
        method: String = "RHF",
        basis: String = "sto-3g",
        xc: String = "b3lyp",
        charge: Int = 0,
        spin: Int = 0,
        solvent: String? = nil,
        solventEps: Double? = nil,
        irQuality: String = "fast",
        progressFile: String? = nil
    ) async throws -> IRResult {
        try await run {
            var params: [String: Any] = [
                "atoms": atoms,
                "method": method,
                "basis": basis,
                "xc": xc,
                "charge": charge,
                "spin": spin,
                "irQuality": irQuality,
            ]
            if let pf = progressFile, !pf.isEmpty {
                params["progressFile"] = pf
            }
            Self.attachSolvent(&params, solvent: solvent, solventEps: solventEps)
            return IRResult(try call("ir", params))
        }
    }

    /// First-principles GIAO 1H and 13C NMR chemical shifts referenced to TMS.
    func nmr(
        atoms: String,
        method: String = "RHF",
        basis: String = "sto-3g",
        xc: String = "b3lyp",
        charge: Int = 0,
        spin: Int = 0,
        solvent: String? = nil,
        solventEps: Double? = nil
    ) async throws -> NMRResult {
        try await run {
            var params: [String: Any] = [
                "atoms": atoms,
                "method": method,
                "basis": basis,
                "xc": xc,
                "charge": charge,
                "spin": spin,
            ]
            Self.attachSolvent(&params, solvent: solvent, solventEps: solventEps)
            return NMRResult(try call("nmr", params))
        }
    }

    /// Cleans up a sketched 3D molecule: adds missing hydrogens from valence +
    /// formal charge and relaxes bond lengths/angles into a 3D geometry.
    func cleanupMolecule(
        atoms: [EditorAtom],
        bonds: [EditorBond],
        addHydrogens: Bool = true
    ) async throws -> CleanupResult {
        let atomPayload: [[String: Any]] = atoms.map { a in
            [
                "symbol": a.symbol,
                "xyz": [a.x, a.y, a.z],
                "formalCharge": a.formalCharge,
            ]
        }
        let bondPayload: [[String: Any]] = bonds.map { b in
            [
                "i": b.i,
                "j": b.j,
                "order": b.order,
            ]
        }
        return try await run {
            CleanupResult(try call("cleanup_molecule", [
                "atoms": atomPayload,
                "bonds": bondPayload,
                "addHydrogens": addHydrogens,
            ]))
        }
    }
}
