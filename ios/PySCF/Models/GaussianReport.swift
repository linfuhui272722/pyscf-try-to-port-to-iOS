// GaussianReport.swift
//
// Renders PySCF Mobile calculations in Gaussian 16 + NBO 3.1 fixed-width ASCII
// format so users can read, archive, and share a single comprehensive .txt
// output file from both the Results and History screens.
//
// Foundation only. Every number printed here comes directly from the engine's
// computed payloads (or exact Euclidean geometry / sum rules derived from
// them) — nothing is fabricated.

import Foundation

enum GaussianReport {

    /// All data available for a single exported Gaussian-style report.
    struct Bundle {
        var atomsSpec: String
        var charge: Int
        var spin: Int
        var basis: String
        var functional: String?
        var date: Date
        var scf: ScfResult?
        var optimisation: OptimisationResult?
        var scan: BondScanResult?
        var perturbation: PerturbationResult?
        var resonance: ResonanceResult?
        var ir: IRResult?
        var nmr: NMRResult?
    }

    // MARK: - Public entry points

    /// Renders a Gaussian-style `.txt` report for a live calculation bundle.
    static func text(for bundle: Bundle) -> String {
        var lines: [String] = []
        let atoms = parsedAtoms(for: bundle)
        let formula = AtomSpec.formula(bundle.atomsSpec)
        let multiplicity = bundle.spin + 1
        let routeMethod = gaussianMethodTag(for: bundle)
        let basisLabel = resolvedBasis(for: bundle)

        // 1. Banner & Route Card
        lines.append(" Entering PySCF Mobile System")
        lines.append(" ******************************************")
        lines.append(" PySCF Mobile (iOS):  Gaussian-Compatible Output")
        lines.append(String(format: "                      %@", gaussianShortDate(bundle.date)))
        lines.append(" ******************************************")
        lines.append(" --------------------------------------------")
        lines.append(" " + routeCard(method: routeMethod, basis: basisLabel, bundle: bundle))
        lines.append(" --------------------------------------------")
        lines.append(" ----")
        lines.append(" \(formula.isEmpty ? "Molecule" : formula)")
        lines.append(" ----")
        lines.append(String(format: " Charge = %2d Multiplicity = %d", bundle.charge, multiplicity))
        lines.append("")

        // 2. Input orientation & Distance matrix
        if !atoms.isEmpty {
            lines.append(contentsOf: orientationSection(title: "Input orientation:", atoms: atoms))
            lines.append(contentsOf: distanceMatrixSection(atoms: atoms))
        }

        if !formula.isEmpty {
            lines.append(" Stoichiometry    \(formula)")
        }
        if !basisLabel.isEmpty {
            lines.append(" Standard basis: \(basisLabel)")
        }

        // 3. SCF / Electronic Structure Summary
        if let scf = bundle.scf {
            lines.append(contentsOf: scfHeaderSection(scf: scf, atoms: atoms, routeMethod: routeMethod))
            lines.append(contentsOf: populationSection(scf: scf, atoms: atoms, spin: bundle.spin))
            lines.append(contentsOf: nboSection(scf: scf, atoms: atoms, formula: formula, perturbation: bundle.perturbation))
        } else if let e2 = bundle.perturbation {
            lines.append(contentsOf: standalonePerturbationSection(e2: e2, formula: formula))
        }

        // 4. Geometry Optimization
        if let opt = bundle.optimisation {
            lines.append(contentsOf: optimisationSection(opt: opt))
        }

        // 5. Bond Scan
        if let scan = bundle.scan {
            lines.append(contentsOf: scanSection(scan: scan))
        }

        // 6. Resonance Theory (EzReson / WFRT)
        if let res = bundle.resonance {
            lines.append(contentsOf: resonanceSection(res: res))
        }

        // 7. Harmonic Frequencies & IR Intensities
        if let ir = bundle.ir {
            lines.append(contentsOf: irSection(ir: ir))
        }

        // 8. GIAO NMR Chemical Shifts & Shielding
        if let nmr = bundle.nmr {
            lines.append(contentsOf: nmrSection(nmr: nmr))
        }

        // 9. Termination Footer
        let totalMs = totalWallTimeMs(for: bundle)
        lines.append("")
        lines.append(formatElapsedTime(ms: totalMs))
        lines.append(" Normal termination of PySCF Mobile at \(gaussianLongDate(bundle.date)).")
        lines.append("")
        return lines.joined(separator: "\n")
    }

    /// Renders a Gaussian-style `.txt` report for a saved HistoryEntry,
    /// automatically bundling linked follow-up analyses (E(2), RES, IR, NMR)
    /// for the same molecule when exporting an SCF/DFT/MP2/CCSD entry.
    static func text(for entry: HistoryEntry, allHistory: [HistoryEntry]) -> String {
        let key = HistoryGrouping.key(for: entry)
        func linked(_ kind: HistoryKind) -> HistoryEntry? {
            allHistory.first { $0.kind == kind && HistoryGrouping.key(for: $0) == key }
        }

        var bundle = Bundle(
            atomsSpec: entry.atoms,
            charge: entry.charge,
            spin: entry.spin,
            basis: entry.basis,
            functional: entry.functional,
            date: entry.date
        )

        switch entry.kind {
        case .optimise:
            bundle.optimisation = OptimisationResult(entry.payload)
        case .scan:
            bundle.scan = BondScanResult(entry.payload)
        case .perturbation:
            bundle.perturbation = PerturbationResult(entry.payload)
        case .resonance:
            bundle.resonance = ResonanceResult(entry.payload)
        case .ir:
            bundle.ir = IRResult(entry.payload)
        case .nmr:
            bundle.nmr = NMRResult(entry.payload)
        case .orbitals, .density:
            return HistoryReport.text(for: entry)
        default:
            bundle.scf = ScfResult(entry.payload)
            if let e2Entry = linked(.perturbation) {
                bundle.perturbation = PerturbationResult(e2Entry.payload)
            }
            if let resEntry = linked(.resonance) {
                bundle.resonance = ResonanceResult(resEntry.payload)
            }
            if let irEntry = linked(.ir) {
                bundle.ir = IRResult(irEntry.payload)
            }
            if let nmrEntry = linked(.nmr) {
                bundle.nmr = NMRResult(nmrEntry.payload)
            }
        }

        return text(for: bundle)
    }

    /// Clean file name for a Gaussian-style `.txt` export, e.g. `CH5N_B3LYP_def2-TZVP.txt`.
    static func fileName(formula: String, method: String, basis: String, date: Date = Date()) -> String {
        let cleanFormula = formula.isEmpty ? "molecule" : formula
        let cleanMethod = method
            .replacingOccurrences(of: "/", with: "-")
            .replacingOccurrences(of: " ", with: "_")
        let cleanBasis = basis
            .replacingOccurrences(of: "/", with: "-")
            .replacingOccurrences(of: "*", with: "s")
            .replacingOccurrences(of: " ", with: "_")
        let stamp = compactStamp(date)
        let parts = [cleanFormula, cleanMethod, cleanBasis, stamp].filter { !$0.isEmpty }
        return parts.joined(separator: "_") + ".txt"
    }

    // MARK: - Route & Header Helpers

    private static func parsedAtoms(for bundle: Bundle) -> [AtomSpec.Atom] {
        let parsed = AtomSpec.parse(bundle.atomsSpec)
        if !parsed.isEmpty { return parsed }
        if let opt = bundle.optimisation {
            let optParsed = AtomSpec.parse(opt.optimisedAtoms)
            if !optParsed.isEmpty { return optParsed }
        }
        return []
    }

    private static func resolvedBasis(for bundle: Bundle) -> String {
        if !bundle.basis.isEmpty { return bundle.basis }
        let rawMethod = bundle.scf?.method
            ?? bundle.optimisation?.method
            ?? bundle.ir?.method
            ?? bundle.nmr?.method
            ?? bundle.perturbation?.method
            ?? bundle.resonance?.method
            ?? ""
        let parts = rawMethod.split(separator: "/")
        return parts.count >= 2 ? String(parts[1]) : ""
    }

    private static func gaussianMethodTag(for bundle: Bundle) -> String {
        let rawMethod = bundle.scf?.method
            ?? bundle.optimisation?.method
            ?? bundle.ir?.method
            ?? bundle.nmr?.method
            ?? bundle.perturbation?.method
            ?? bundle.resonance?.method
            ?? "SCF"
        let head = rawMethod.split(separator: "/").first.map(String.init) ?? rawMethod
        let upper = head.uppercased()
        if let xc = bundle.functional, !xc.isEmpty,
           upper.contains("KS") || upper.contains("DFT") {
            let prefix = (bundle.spin > 0 || upper.hasPrefix("U")) ? "U" : "R"
            return prefix + xc.uppercased()
        }
        if upper == "RHF" && bundle.spin > 0 { return "UHF" }
        return upper
    }

    private static func routeCard(method: String, basis: String, bundle: Bundle) -> String {
        var tokens = ["#N"]
        if !basis.isEmpty {
            tokens.append("\(method)/\(basis)")
        } else {
            tokens.append(method)
        }
        if bundle.optimisation != nil {
            tokens.append("OPT")
        } else if bundle.scan != nil {
            tokens.append("SCAN")
        } else {
            tokens.append("SP")
        }
        if let scf = bundle.scf, scf.npa != nil || scf.naturalOrbitals != nil || bundle.perturbation != nil {
            tokens.append("POP=NBORead")
        }
        if let scf = bundle.scf, scf.mayer != nil {
            tokens.append("IOp(6/80=1)")
        }
        if let solvent = bundle.scf?.solvent ?? bundle.optimisation?.solvent {
            tokens.append(String(format: "SCRF=(%@,Solvent=%@,Eps=%.2f)", solvent.model, solvent.name, solvent.eps))
        }
        if bundle.ir != nil {
            tokens.append("FREQ")
        }
        if bundle.nmr != nil {
            tokens.append("NMR=GIAO")
        }
        return tokens.joined(separator: " ")
    }

    // MARK: - Orientation & Distance Matrix

    private static func orientationSection(title: String, atoms: [AtomSpec.Atom]) -> [String] {
        var lines: [String] = []
        let rule = " " + String(repeating: "-", count: 69)
        lines.append(String(format: "                          %-44@", title))
        lines.append(rule)
        lines.append(" Center     Atomic      Atomic             Coordinates (Angstroms)")
        lines.append(" Number     Number       Type             X           Y           Z")
        lines.append(rule)
        for (idx, atom) in atoms.enumerated() {
            let z = atomicNumber(for: atom.symbol)
            lines.append(String(
                format: " %6d %10d %11d   %13.6f %11.6f %11.6f",
                idx + 1, z, 0, atom.x, atom.y, atom.z
            ))
        }
        lines.append(rule)
        return lines
    }

    private static func distanceMatrixSection(atoms: [AtomSpec.Atom]) -> [String] {
        let n = atoms.count
        guard n > 0 else { return [] }
        var lines: [String] = []
        lines.append("                    Distance matrix (angstroms):")
        let blockSize = 5
        var colStart = 0
        while colStart < n {
            let colEnd = min(colStart + blockSize, n)
            var header = "             "
            for c in colStart..<colEnd {
                header += String(format: "%11d", c + 1)
            }
            lines.append(header)
            for r in colStart..<n {
                var row = String(format: " %5d  %-2@ ", r + 1, atoms[r].symbol)
                let limit = min(r + 1, colEnd)
                for c in colStart..<limit {
                    let dx = atoms[r].x - atoms[c].x
                    let dy = atoms[r].y - atoms[c].y
                    let dz = atoms[r].z - atoms[c].z
                    let dist = sqrt(dx * dx + dy * dy + dz * dz)
                    row += String(format: "%11.6f", dist)
                }
                lines.append(row)
            }
            colStart += blockSize
        }
        return lines
    }

    // MARK: - SCF Summary

    private static func scfHeaderSection(scf: ScfResult, atoms: [AtomSpec.Atom], routeMethod: String) -> [String] {
        var lines: [String] = []
        lines.append(String(format: " %5d basis functions", scf.nBasis))
        lines.append(String(format: " %5d alpha electrons    %5d beta electrons", scf.nAlpha, scf.nBeta))
        if let nuc = scf.nuclearRepulsion ?? classicalNuclearRepulsion(atoms: atoms) {
            lines.append(String(format: "       nuclear repulsion energy %19.10f Hartrees.", nuc))
        }

        let scfE = scf.scfEnergy ?? scf.energy
        let scfTag = (scf.correlationEnergy != nil && routeMethod.contains("("))
            ? routeMethod
            : routeMethod
        lines.append(String(
            format: " SCF Done:  E(%@) = %18.10f     A.U. after %4d cycles",
            scfTag, scfE, scf.cycles
        ))
        if !scf.converged {
            lines.append(" Warning: SCF did not fully converge.")
        }
        if let s2 = scf.spinSquared {
            let sVal = max(0.0, (-1.0 + sqrt(1.0 + 4.0 * max(0.0, s2))) / 2.0)
            lines.append(String(format: " <S**2>= %8.4f S= %8.4f", s2, sVal))
        }
        if let corr = scf.correlationEnergy {
            lines.append(String(format: " E(Corr) = %18.10f     E(Total) = %18.10f A.U.", corr, scf.energy))
        }
        if let solvent = scf.solvent {
            lines.append(String(
                format: " Solvation (%@, %@, eps=%.2f):  E(solv) = %14.8f A.U. (%+.3f kcal/mol)",
                solvent.model, solvent.name, solvent.eps, solvent.energy, solvent.energyKcal
            ))
        }
        lines.append("")
        return lines
    }

    // MARK: - Population Analysis (Eigenvalues, Mulliken, Mayer, Lowdin, Dipole)

    private static func populationSection(scf: ScfResult, atoms: [AtomSpec.Atom], spin: Int) -> [String] {
        var lines: [String] = []
        let stars = " " + String(repeating: "*", count: 70)
        lines.append(stars)
        lines.append("")
        lines.append("            Population analysis using the SCF Density.")
        lines.append("")
        lines.append(stars)
        lines.append("")

        // Eigenvalues (Alpha & Beta if unrestricted)
        if !scf.alphaOrbitalEnergies.isEmpty && !scf.betaOrbitalEnergies.isEmpty {
            lines.append(contentsOf: eigenvalueLines(
                prefix: "Alpha",
                energies: scf.alphaOrbitalEnergies,
                occupations: scf.alphaOccupations
            ))
            lines.append(contentsOf: eigenvalueLines(
                prefix: "Beta ",
                energies: scf.betaOrbitalEnergies,
                occupations: scf.betaOccupations
            ))
        } else if !scf.orbitalEnergies.isEmpty {
            let nBasis = scf.nBasis
            if spin > 0 && nBasis > 0 && scf.orbitalEnergies.count == 2 * nBasis {
                let aE = Array(scf.orbitalEnergies[0..<nBasis])
                let bE = Array(scf.orbitalEnergies[nBasis..<(2 * nBasis)])
                let aO = scf.occupations.count == 2 * nBasis ? Array(scf.occupations[0..<nBasis]) : []
                let bO = scf.occupations.count == 2 * nBasis ? Array(scf.occupations[nBasis..<(2 * nBasis)]) : []
                lines.append(contentsOf: eigenvalueLines(prefix: "Alpha", energies: aE, occupations: aO))
                lines.append(contentsOf: eigenvalueLines(prefix: "Beta ", energies: bE, occupations: bO))
            } else {
                lines.append(contentsOf: eigenvalueLines(
                    prefix: "Alpha",
                    energies: scf.orbitalEnergies,
                    occupations: scf.occupations
                ))
            }
        }

        // Mulliken charges (and spin densities if open-shell)
        if !scf.mulliken.perAtom.isEmpty {
            let hasSpin = scf.mulliken.perAtom.contains { $0.spin != nil } || !scf.mulliken.spinDensities.isEmpty
            if hasSpin {
                lines.append(" Mulliken charges and spin densities:")
                lines.append("               1          2")
                var sumCharge = 0.0
                var sumSpin = 0.0
                for (idx, item) in scf.mulliken.perAtom.enumerated() {
                    let s = item.spin ?? (idx < scf.mulliken.spinDensities.count ? scf.mulliken.spinDensities[idx] : 0.0)
                    sumCharge += item.charge
                    sumSpin += s
                    lines.append(String(format: " %5d  %-2@ %10.6f %10.6f", item.index + 1, item.element, item.charge, s))
                }
                lines.append(String(format: " Sum of Mulliken charges = %9.5f %10.5f", sumCharge, sumSpin))
            } else {
                lines.append(" Mulliken charges:")
                lines.append("               1")
                var sumCharge = 0.0
                for item in scf.mulliken.perAtom {
                    sumCharge += item.charge
                    lines.append(String(format: " %5d  %-2@ %10.6f", item.index + 1, item.element, item.charge))
                }
                lines.append(String(format: " Sum of Mulliken charges = %9.5f", sumCharge))
            }

            // Mulliken charges with hydrogens summed into heavy atoms
            let heavySummed = chargesWithHydrogensSummed(charges: scf.mulliken.perAtom, atoms: atoms)
            if !heavySummed.isEmpty && heavySummed.count < scf.mulliken.perAtom.count {
                lines.append(" Mulliken charges with hydrogens summed into heavy atoms:")
                lines.append("               1")
                for item in heavySummed {
                    lines.append(String(format: " %5d  %-2@ %10.6f", item.index + 1, item.element, item.charge))
                }
            }
        }

        // Atomic Valencies and Mayer Atomic Bond Orders
        if let mayer = scf.mayer {
            let matrix = resolvedMayerMatrix(mayer: mayer, atomCount: max(atoms.count, scf.mulliken.perAtom.count))
            let symbols = atomSymbols(atoms: atoms, mulliken: scf.mulliken.perAtom, count: matrix.count)
            if !matrix.isEmpty {
                lines.append(" Atomic Valencies and Mayer Atomic Bond Orders:")
                lines.append(contentsOf: squareMatrixBlock(matrix: matrix, symbols: symbols, blockSize: 6, width: 11, decimals: 6))
            }
        }

        // Lowdin Atomic Charges
        if !scf.lowdin.isEmpty {
            lines.append(" Lowdin Atomic Charges:")
            lines.append("               1")
            var sumLowdin = 0.0
            for item in scf.lowdin {
                sumLowdin += item.charge
                lines.append(String(format: " %5d  %-2@ %10.6f", item.index + 1, item.element, item.charge))
            }
            lines.append(String(format: " Sum of Lowdin charges  = %9.5f", sumLowdin))
        }

        // Dipole moment
        if scf.dipole.vector.count == 3 {
            lines.append(" Dipole moment (field-independent basis, Debye):")
            lines.append(String(
                format: "    X= %14.4f    Y= %14.4f    Z= %14.4f  Tot= %14.4f",
                scf.dipole.vector[0], scf.dipole.vector[1], scf.dipole.vector[2], scf.dipole.magnitude
            ))
        }
        lines.append("")
        return lines
    }

    private static func eigenvalueLines(prefix: String, energies: [Double], occupations: [Double]) -> [String] {
        var occ: [Double] = []
        var virt: [Double] = []
        for (idx, e) in energies.enumerated() {
            let isOcc = idx < occupations.count ? occupations[idx] > 0.5 : false
            if isOcc { occ.append(e) } else { virt.append(e) }
        }
        var lines: [String] = []
        lines.append(contentsOf: formatEigenvalueBlock(label: " \(prefix)  occ. eigenvalues -- ", values: occ))
        lines.append(contentsOf: formatEigenvalueBlock(label: " \(prefix) virt. eigenvalues -- ", values: virt))
        return lines
    }

    private static func formatEigenvalueBlock(label: String, values: [Double]) -> [String] {
        guard !values.isEmpty else { return [] }
        var lines: [String] = []
        var i = 0
        while i < values.count {
            let end = min(i + 5, values.count)
            let chunk = values[i..<end].map { String(format: "%10.5f", $0) }.joined()
            lines.append(label + chunk)
            i += 5
        }
        return lines
    }

    // MARK: - NBO / JANPA / Wiberg / E(2) Section

    private static func nboSection(scf: ScfResult,
                                   atoms: [AtomSpec.Atom],
                                   formula: String,
                                   perturbation: PerturbationResult?) -> [String] {
        let hasNpa = scf.npa != nil && !(scf.npa?.perAtom.isEmpty ?? true)
        let hasNao = scf.naturalOrbitals != nil && !(scf.naturalOrbitals?.orbitals.isEmpty ?? true)
        let hasWiberg = scf.wiberg != nil && !(scf.wiberg?.matrix.isEmpty ?? true)
        let hasClpo = scf.localizedOrbitals != nil && !(scf.localizedOrbitals?.orbitals.isEmpty ?? true)
        guard hasNpa || hasNao || hasWiberg || hasClpo || perturbation != nil else { return [] }

        var lines: [String] = []
        lines.append(" ******************************PySCF Mobile / JANPA NBO******************************")
        lines.append("             N A T U R A L   A T O M I C   O R B I T A L   A N D")
        lines.append("          N A T U R A L   B O N D   O R B I T A L   A N A L Y S I S")
        lines.append(" ******************************PySCF Mobile / JANPA NBO******************************")
        lines.append("")
        lines.append(" Analyzing the SCF density")
        if !formula.isEmpty {
            lines.append(" Job title: \(formula)")
        }
        lines.append("")

        // 1. NATURAL POPULATIONS: Natural atomic orbital occupancies
        if let naos = scf.naturalOrbitals, !naos.orbitals.isEmpty {
            lines.append(" NATURAL POPULATIONS:  Natural atomic orbital occupancies")
            lines.append("")
            lines.append("   NAO  Atom  No  lang   Type(AO)    Occupancy")
            lines.append(" ----------------------------------------------")
            var lastAtom: Int? = nil
            for orb in naos.orbitals {
                if let prev = lastAtom, prev != orb.atom {
                    lines.append("")
                }
                lastAtom = orb.atom
                let kindTag: String
                if orb.rydberg {
                    kindTag = "Ryd"
                } else if orb.occupation > 1.995 && isCoreCandidate(element: orb.element, angular: orb.angular) {
                    kindTag = "Cor"
                } else {
                    kindTag = "Val"
                }
                let typeStr = "\(kindTag)(\(orb.angular))"
                lines.append(String(
                    format: " %5d   %-2@ %4d  %-6@ %-10@ %9.5f",
                    orb.index + 1, orb.element, orb.atom + 1, orb.angular, typeStr, orb.occupation
                ))
            }
            lines.append("")
        }

        // 2. Summary of Natural Population Analysis
        if let npa = scf.npa, !npa.perAtom.isEmpty {
            lines.append(" Summary of Natural Population Analysis:")
            lines.append("")
            lines.append("                                       Natural Population")
            lines.append("                Natural  -----------------------------------------------")
            lines.append("    Atom  No    Charge         Core      Valence    Rydberg      Total")
            lines.append(" -----------------------------------------------------------------------")

            var totCharge = 0.0
            var totCore = 0.0
            var totVal = 0.0
            var totRyd = 0.0
            var totPop = 0.0

            for atom in npa.perAtom {
                let (core, val, ryd) = splitAtomPopulation(atom: atom, naos: scf.naturalOrbitals)
                totCharge += atom.charge
                totCore += core
                totVal += val
                totRyd += ryd
                totPop += atom.population
                lines.append(String(
                    format: "     %-2@ %4d %10.5f   %10.5f %10.5f %10.5f %10.5f",
                    atom.element, atom.index + 1, atom.charge, core, val, ryd, atom.population
                ))
            }
            lines.append(" =======================================================================")
            lines.append(String(
                format: "   * Total * %10.5f   %10.5f %10.5f %10.5f %10.5f",
                totCharge, totCore, totVal, totRyd, totPop
            ))
            lines.append("")

            if npa.nElectrons > 0 {
                let nmb = totCore + totVal
                let totalRef = Double(npa.nElectrons)
                let nmbPct = 100.0 * nmb / totalRef
                let rydPct = 100.0 * totRyd / totalRef
                lines.append("                                 Natural Population")
                lines.append(" --------------------------------------------------------")
                lines.append(String(format: "   Natural Minimal Basis  %10.5f (%8.4f%% of %4d)", nmb, nmbPct, npa.nElectrons))
                lines.append(String(format: "   Natural Rydberg Basis  %10.5f (%8.4f%% of %4d)", totRyd, rydPct, npa.nElectrons))
                lines.append(" --------------------------------------------------------")
                lines.append("")
            }

            // Natural Electron Configuration
            lines.append("    Atom  No          Natural Electron Configuration")
            lines.append(" ----------------------------------------------------------------------------")
            for atom in npa.perAtom {
                let cfg = atom.configuration.isEmpty ? "—" : atom.configurationText
                lines.append(String(format: "     %-2@ %4d      %@", atom.element, atom.index + 1, cfg))
            }
            lines.append("")
        }

        // 3. Wiberg bond index matrix in the NAO basis + Totals by atom
        if let wiberg = scf.wiberg, !wiberg.matrix.isEmpty {
            let n = wiberg.matrix.count
            var displayMatrix = wiberg.matrix
            // Gaussian prints 0.0000 on the diagonal of the Wiberg bond index matrix
            // and reports the atomic totals separately right below.
            for i in 0..<n where i < displayMatrix[i].count {
                displayMatrix[i][i] = 0.0
            }
            let symbols = wiberg.atoms.count == n
                ? wiberg.atoms
                : atomSymbols(atoms: atoms, mulliken: scf.mulliken.perAtom, count: n)

            lines.append(" Wiberg bond index matrix in the NAO basis:")
            lines.append("")
            lines.append(contentsOf: wibergMatrixBlock(matrix: displayMatrix, symbols: symbols))
            lines.append("")

            lines.append(" Wiberg bond index, Totals by atom:")
            lines.append("")
            lines.append("     Atom    1")
            lines.append("     ---- ------")
            for i in 0..<n {
                let totalVal: Double
                if i < wiberg.valences.count {
                    totalVal = wiberg.valences[i]
                } else {
                    totalVal = (0..<n).filter { $0 != i }.reduce(0.0) { $0 + (i < wiberg.matrix.count && $1 < wiberg.matrix[i].count ? wiberg.matrix[i][$1] : 0.0) }
                }
                lines.append(String(format: " %3d. %-2@ %7.4f", i + 1, symbols[i], totalVal))
            }
            lines.append("")
        }

        // 4. NATURAL BOND ORBITAL ANALYSIS (CLPO/LPO bonds & lone pairs)
        if let loc = scf.localizedOrbitals, !loc.orbitals.isEmpty {
            lines.append(" NATURAL BOND ORBITAL ANALYSIS (\(loc.kind)):")
            lines.append("")
            lines.append("       (Occupancy)   Bond orbital / Composition")
            lines.append(" ---------------------------------------------------------------------------------")
            var counter = 0
            for orb in loc.bonds {
                counter += 1
                let aSym = orb.elements.first ?? "?"
                let bSym = orb.elements.count > 1 ? orb.elements[1] : "?"
                let aIdx = (orb.centres.first ?? 0) + 1
                let bIdx = (orb.centres.count > 1 ? orb.centres[1] : 0) + 1
                lines.append(String(
                    format: " %5d. (%.5f) BD ( 1) %-2@ %3d - %-2@ %3d",
                    counter, orb.occupancy, aSym, aIdx, bSym, bIdx
                ))
                for comp in orb.composition {
                    let pct = comp.coefficient * comp.coefficient * 100.0
                    lines.append(String(
                        format: "                (%6.2f%%) %8.4f* %-2@ %3d  h%d",
                        pct, comp.coefficient, comp.element, comp.centre + 1, comp.hybrid + 1
                    ))
                }
            }
            for orb in loc.lonePairs {
                counter += 1
                let sym = orb.elements.first ?? "?"
                let idx = (orb.centres.first ?? 0) + 1
                lines.append(String(
                    format: " %5d. (%.5f) LP ( 1) %-2@ %3d",
                    counter, orb.occupancy, sym, idx
                ))
            }
            lines.append("")
        }

        // 5. Second Order Perturbation Theory Analysis of Fock Matrix in NBO Basis
        if let e2 = perturbation {
            lines.append(contentsOf: perturbationTableSection(e2: e2, formula: formula))
        }

        return lines
    }

    private static func standalonePerturbationSection(e2: PerturbationResult, formula: String) -> [String] {
        var lines: [String] = []
        lines.append(String(format: " SCF Done:  E = %18.10f     A.U.", e2.energy))
        lines.append("")
        lines.append(contentsOf: perturbationTableSection(e2: e2, formula: formula))
        return lines
    }

    private static func perturbationTableSection(e2: PerturbationResult, formula: String) -> [String] {
        var lines: [String] = []
        lines.append(" Second Order Perturbation Theory Analysis of Fock Matrix in \(e2.kind.uppercased()) Basis")
        lines.append("")
        lines.append(String(format: "     Threshold for printing: %6.2f kcal/mol", e2.thresholdKcal))
        lines.append(String(format: "     Total E(2) stabilization: %10.4f kcal/mol (%d interactions)", e2.totalStabilizationKcal, e2.interactionCount))
        lines.append("                                                                              E(2)  E(j)-E(i) F(i,j)")
        lines.append("         Donor NBO (i)                     Acceptor NBO (j)                 kcal/mol   a.u.    a.u.")
        lines.append(" ===================================================================================================")
        lines.append("")
        let sorted = e2.interactions.sorted { abs($0.energyKcal) > abs($1.energyKcal) }
        for item in sorted {
            let donor = item.donorNboLabel.isEmpty
                ? "\(item.donor + 1). \(item.donorLabel) (\(PerturbationInteraction.readable(item.donorType)))"
                : "\(item.donor + 1). \(item.donorNboLabel)"
            let acceptor = item.acceptorNboLabel.isEmpty
                ? "\(item.acceptor + 1). \(item.acceptorLabel) (\(PerturbationInteraction.readable(item.acceptorType)))"
                : "\(item.acceptor + 1). \(item.acceptorNboLabel)"
            let dCol = padRight(donor, width: 34)
            let aCol = padRight(acceptor, width: 36)
            lines.append(String(
                format: " %@ / %@ %8.2f %8.2f %8.3f",
                dCol, aCol, abs(item.energyKcal), item.gap, abs(item.coupling)
            ))
        }
        lines.append("")

        if !e2.orbitals.isEmpty {
            lines.append(" Natural Bond Orbitals (Summary):")
            lines.append("")
            lines.append("           NBO                        Occupancy    Energy")
            lines.append(" ==========================================================")
            if !formula.isEmpty {
                lines.append(" Molecular unit  1  (\(formula))")
            }
            for orb in e2.orbitals {
                let name = orb.nboLabel.isEmpty ? "\(orb.label) (\(orb.type))" : orb.nboLabel
                let col = padRight("\(orb.index + 1). \(name)", width: 34)
                lines.append(String(format: " %@ %10.5f %10.5f", col, orb.occupancy, orb.energy))
            }
            lines.append("")
        }
        return lines
    }

    // MARK: - Optimisation, Scan, Resonance, IR, NMR Sections

    private static func optimisationSection(opt: OptimisationResult) -> [String] {
        var lines: [String] = []
        lines.append(" **********************************************************************")
        lines.append("            Geometry Optimization Summary")
        lines.append(" **********************************************************************")
        lines.append(String(
            format: " Optimization %@ in %d / %d steps.  Final Energy = %.10f A.U.",
            opt.converged ? "completed" : "did not converge", opt.steps, opt.maxSteps, opt.energy
        ))
        lines.append(String(
            format: " Maximum Force = %.6e   RMS Force = %.6e   Threshold = %.1e Ha/Bohr",
            opt.maxGradient, opt.rmsGradient, opt.convTolGrad
        ))
        lines.append("")
        if !opt.trajectory.isEmpty {
            lines.append("   Step        Energy (A.U.)        Max Grad        RMS Grad          Delta E")
            lines.append(" ----------------------------------------------------------------------------")
            for pt in opt.trajectory {
                let deStr = pt.deltaE.map { String(format: "%+13.4e", $0) } ?? "            -"
                lines.append(String(
                    format: " %6d %20.10f %15.4e %15.4e %@",
                    pt.step, pt.energy, pt.maxGrad, pt.rmsGrad, deStr
                ))
            }
            lines.append("")
        }
        let optAtoms = AtomSpec.parse(opt.optimisedAtoms)
        if !optAtoms.isEmpty {
            lines.append(contentsOf: orientationSection(title: "Standard orientation (Optimized):", atoms: optAtoms))
            lines.append("")
        }
        return lines
    }

    private static func scanSection(scan: BondScanResult) -> [String] {
        var lines: [String] = []
        lines.append(" **********************************************************************")
        lines.append("            Potential Energy Surface Scan — \(scan.label)")
        lines.append(" **********************************************************************")
        if let r = scan.minimumR, let e = scan.minimumEnergy {
            lines.append(String(format: " Minimum:  R = %.4f Angstroms   E = %.10f A.U.", r, e))
        }
        lines.append("")
        lines.append("   Distance (Ang)       Energy (A.U.)")
        lines.append(" --------------------------------------")
        for pt in scan.points {
            if let e = pt.energy {
                lines.append(String(format: " %14.5f %20.10f", pt.r, e))
            } else {
                lines.append(String(format: " %14.5f   failed (%@)", pt.r, pt.error ?? "error"))
            }
        }
        lines.append("")
        return lines
    }

    private static func resonanceSection(res: ResonanceResult) -> [String] {
        var lines: [String] = []
        lines.append(" **********************************************************************")
        lines.append("            Wave Function-Based Resonance Theory (EzReson / WFRT)")
        lines.append(" **********************************************************************")
        lines.append(" Subsystem: \(res.subsystemLabel)   Scheme: \(res.weightScheme.uppercased())")
        lines.append(String(
            format: " Reproducibility = %.2f%%   Resonance Energy = %.2f kcal/mol (%.6f A.U.)",
            res.reproducibilityPercent, res.resonanceEnergyKcal, res.resonanceEnergyAu
        ))
        lines.append(" Structures: \(res.activeCount) active / \(res.totalEnumerated) enumerated (Rumer excluded: \(res.rumerExcluded))")
        lines.append("")
        lines.append("   Rank   Weight (%)   Delta E (kcal/mol)   Projection   Lewis Structure")
        lines.append(" ----------------------------------------------------------------------------")
        for st in res.structures {
            lines.append(String(
                format: " %6d %11.2f %18.2f %13.4f   %@",
                st.rank, st.weightPercent, st.relativeEnergyKcal, st.projection, st.label
            ))
        }
        if !res.bondOrders.isEmpty {
            lines.append("")
            lines.append(" Resonance-Weighted Bond Orders:")
            lines.append("     Bond       Total Order   Resonance Order")
            lines.append(" --------------------------------------------")
            for bo in res.bondOrders.filter({ $0.bonded || $0.totalOrder >= 0.05 }) {
                lines.append(String(format: "   %-10@ %11.4f %16.4f", bo.label, bo.totalOrder, bo.resonanceOrder))
            }
        }
        lines.append("")
        return lines
    }

    private static func irSection(ir: IRResult) -> [String] {
        var lines: [String] = []
        lines.append(" **********************************************************************")
        lines.append("            Harmonic frequencies (cm**-1), IR intensities (KM/Mole)")
        lines.append(" **********************************************************************")
        lines.append(String(
            format: " Zero-point correction = %.6f Hartree   Imaginary modes = %d   Grid = %@",
            ir.zpeHa, ir.imaginaryCount, ir.irQuality
        ))
        lines.append("")
        lines.append("   Mode    Frequencies (cm**-1)    IR Inten (KM/Mole)    Assignment")
        lines.append(" ----------------------------------------------------------------------------")
        for m in ir.modes {
            lines.append(String(
                format: " %6d %20.2f %21.4f    %@",
                m.index + 1, m.frequencyCm1, m.intensityKmMol, m.assignmentEn
            ))
        }
        lines.append("")
        return lines
    }

    private static func nmrSection(nmr: NMRResult) -> [String] {
        var lines: [String] = []
        lines.append(" **********************************************************************")
        lines.append("            SCF GIAO Magnetic shielding tensor (ppm)")
        lines.append(" **********************************************************************")
        lines.append(String(
            format: " TMS Reference Shielding:  1H = %.2f ppm,  13C = %.2f ppm  (%.0f MHz)",
            nmr.tmsHShielding, nmr.tmsCShielding, nmr.spectrometerMHz
        ))
        lines.append("")
        if nmr.proton.available && !nmr.proton.peaks.isEmpty {
            lines.append(" 1H NMR Chemical Shifts:")
            lines.append("   Signal    Shift (ppm)   Shielding (ppm)   Int   Mult   Environment")
            lines.append(" ----------------------------------------------------------------------------")
            for pk in nmr.proton.peaks {
                lines.append(String(
                    format: "   %-8@ %11.2f %16.2f %5dH  %-5@  %@",
                    pk.label, pk.deltaPpm, pk.shieldingPpm, pk.integration, pk.multiplicity, pk.environmentEn
                ))
            }
            lines.append("")
        }
        if nmr.carbon.available && !nmr.carbon.peaks.isEmpty {
            lines.append(" 13C NMR Chemical Shifts:")
            lines.append("   Signal    Shift (ppm)   Shielding (ppm)   Int   Environment")
            lines.append(" ----------------------------------------------------------------------------")
            for pk in nmr.carbon.peaks {
                lines.append(String(
                    format: "   %-8@ %11.2f %16.2f %5dC  %@",
                    pk.label, pk.deltaPpm, pk.shieldingPpm, pk.integration, pk.environmentEn
                ))
            }
            lines.append("")
        }
        return lines
    }

    // MARK: - Matrix & Calculation Helpers

    private static func squareMatrixBlock(matrix: [[Double]],
                                          symbols: [String],
                                          blockSize: Int,
                                          width: Int,
                                          decimals: Int) -> [String] {
        let n = matrix.count
        guard n > 0 else { return [] }
        var lines: [String] = []
        var colStart = 0
        while colStart < n {
            let colEnd = min(colStart + blockSize, n)
            var header = "             "
            for c in colStart..<colEnd {
                header += String(format: "%\(width)d", c + 1)
            }
            lines.append(header)
            for r in 0..<n {
                let sym = r < symbols.count ? symbols[r] : "?"
                var row = String(format: " %5d  %-2@ ", r + 1, sym)
                for c in colStart..<colEnd {
                    let val = c < matrix[r].count ? matrix[r][c] : 0.0
                    row += String(format: "%\(width).\(decimals)f", val)
                }
                lines.append(row)
            }
            colStart += blockSize
        }
        return lines
    }

    private static func wibergMatrixBlock(matrix: [[Double]], symbols: [String]) -> [String] {
        let n = matrix.count
        guard n > 0 else { return [] }
        var lines: [String] = []
        let blockSize = 7
        var colStart = 0
        while colStart < n {
            let colEnd = min(colStart + blockSize, n)
            var header = "     Atom"
            var rule = "     ----"
            for c in colStart..<colEnd {
                header += String(format: "%8d", c + 1)
                rule += "  ------"
            }
            lines.append(header)
            lines.append(rule)
            for r in 0..<n {
                let sym = r < symbols.count ? symbols[r] : "?"
                var row = String(format: " %3d. %-2@ ", r + 1, sym)
                for c in colStart..<colEnd {
                    let val = c < matrix[r].count ? matrix[r][c] : 0.0
                    row += String(format: "%8.4f", val)
                }
                lines.append(row)
            }
            colStart += blockSize
        }
        return lines
    }

    private static func resolvedMayerMatrix(mayer: MayerAnalysis, atomCount: Int) -> [[Double]] {
        if !mayer.matrix.isEmpty { return mayer.matrix }
        guard atomCount > 0, !mayer.bonds.isEmpty else { return [] }
        var m = Array(repeating: Array(repeating: 0.0, count: atomCount), count: atomCount)
        for b in mayer.bonds {
            if b.i >= 0, b.i < atomCount, b.j >= 0, b.j < atomCount {
                m[b.i][b.j] = b.order
                m[b.j][b.i] = b.order
            }
        }
        for i in 0..<atomCount {
            m[i][i] = (0..<atomCount).filter { $0 != i }.reduce(0.0) { $0 + m[i][$1] }
        }
        return m
    }

    private static func atomSymbols(atoms: [AtomSpec.Atom], mulliken: [AtomCharge], count: Int) -> [String] {
        (0..<count).map { i in
            if i < atoms.count { return atoms[i].symbol }
            if i < mulliken.count { return mulliken[i].element }
            return "?"
        }
    }

    private static func chargesWithHydrogensSummed(charges: [AtomCharge], atoms: [AtomSpec.Atom]) -> [AtomCharge] {
        guard charges.count == atoms.count else { return [] }
        let heavyIndices = charges.indices.filter { charges[$0].element.uppercased() != "H" }
        guard !heavyIndices.isEmpty, heavyIndices.count < charges.count else { return [] }
        var summed: [Int: Double] = [:]
        for idx in heavyIndices {
            summed[idx] = charges[idx].charge
        }
        for idx in charges.indices where charges[idx].element.uppercased() == "H" {
            let hAtom = atoms[idx]
            var bestHeavy = heavyIndices[0]
            var bestDist = Double.greatestFiniteMagnitude
            for hIdx in heavyIndices {
                let a = atoms[hIdx]
                let d2 = (hAtom.x - a.x) * (hAtom.x - a.x)
                    + (hAtom.y - a.y) * (hAtom.y - a.y)
                    + (hAtom.z - a.z) * (hAtom.z - a.z)
                if d2 < bestDist {
                    bestDist = d2
                    bestHeavy = hIdx
                }
            }
            summed[bestHeavy, default: 0.0] += charges[idx].charge
        }
        return heavyIndices.map { idx in
            var copy = charges[idx]
            copy.charge = summed[idx] ?? copy.charge
            return copy
        }
    }

    private static func splitAtomPopulation(atom: NaturalAtom, naos: NaturalOrbitals?) -> (Double, Double, Double) {
        guard let naos = naos else {
            return (0.0, atom.population, 0.0)
        }
        let atomOrbs = naos.orbitals.filter { $0.atom == atom.index }
        guard !atomOrbs.isEmpty else {
            return (0.0, atom.population, 0.0)
        }
        let ryd = atomOrbs.filter { $0.rydberg }.reduce(0.0) { $0 + $1.occupation }
        let nmb = atomOrbs.filter { !$0.rydberg }
        let expectedCoreOrbs = nobleGasCoreElectrons(for: atom.element) / 2
        if expectedCoreOrbs <= 0 {
            return (0.0, nmb.reduce(0.0) { $0 + $1.occupation }, ryd)
        }
        let sortedNmb = nmb.sorted { $0.occupation > $1.occupation }
        let coreSlice = sortedNmb.prefix(expectedCoreOrbs)
        let core = coreSlice.reduce(0.0) { $0 + $1.occupation }
        let val = max(0.0, atom.population - core - ryd)
        return (core, val, ryd)
    }

    private static func isCoreCandidate(element: String, angular: String) -> Bool {
        let z = atomicNumber(for: element)
        if z <= 2 { return false }
        let l = angular.lowercased()
        if z <= 10 { return l.hasPrefix("s") }
        return l.hasPrefix("s") || l.hasPrefix("p")
    }

    private static func nobleGasCoreElectrons(for symbol: String) -> Int {
        let z = atomicNumber(for: symbol)
        if z <= 2 { return 0 }
        if z <= 10 { return 2 }
        if z <= 18 { return 10 }
        if z <= 36 { return 18 }
        if z <= 54 { return 36 }
        if z <= 86 { return 54 }
        return 86
    }

    private static func classicalNuclearRepulsion(atoms: [AtomSpec.Atom]) -> Double? {
        guard atoms.count >= 2 else { return nil }
        // Only use all-electron classical fallback for light atoms (Z <= 18);
        // heavier elements may use ECPs where Z_eff != Z.
        for a in atoms {
            let z = atomicNumber(for: a.symbol)
            if z <= 0 || z > 18 { return nil }
        }
        let bohrPerAngstrom = 1.0 / 0.529177210903
        var enn = 0.0
        for i in 0..<atoms.count {
            let zi = Double(atomicNumber(for: atoms[i].symbol))
            for j in (i + 1)..<atoms.count {
                let zj = Double(atomicNumber(for: atoms[j].symbol))
                let dx = atoms[i].x - atoms[j].x
                let dy = atoms[i].y - atoms[j].y
                let dz = atoms[i].z - atoms[j].z
                let rBohr = sqrt(dx * dx + dy * dy + dz * dz) * bohrPerAngstrom
                if rBohr > 1e-8 {
                    enn += zi * zj / rBohr
                }
            }
        }
        return enn
    }

    private static func totalWallTimeMs(for bundle: Bundle) -> Double {
        var total = 0.0
        if let v = bundle.scf?.wallTimeMs { total += v }
        if let v = bundle.optimisation?.wallTimeMs { total += v }
        if let v = bundle.perturbation?.wallTimeMs { total += v }
        if let v = bundle.resonance?.wallTimeMs { total += v }
        if let v = bundle.ir?.wallTimeMs { total += v }
        if let v = bundle.nmr?.wallTimeMs { total += v }
        return total
    }

    private static func formatElapsedTime(ms: Double) -> String {
        let totalSec = max(0.0, ms / 1000.0)
        let days = Int(totalSec) / 86400
        let hours = (Int(totalSec) % 86400) / 3600
        let minutes = (Int(totalSec) % 3600) / 60
        let seconds = totalSec - Double(days * 86400 + hours * 3600 + minutes * 60)
        return String(
            format: " Elapsed time:      %2d days %2d hours %2d minutes %4.1f seconds.",
            days, hours, minutes, seconds
        )
    }

    private static func gaussianShortDate(_ date: Date) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "d-MMM-yyyy"
        return f.string(from: date)
    }

    private static func gaussianLongDate(_ date: Date) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "EEE MMM dd HH:mm:ss yyyy"
        return f.string(from: date)
    }

    private static func compactStamp(_ date: Date) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyyMMdd-HHmm"
        return f.string(from: date)
    }

    private static func padRight(_ text: String, width: Int) -> String {
        if text.count >= width { return text }
        return text + String(repeating: " ", count: width - text.count)
    }

    private static let atomicNumbers: [String: Int] = [
        "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
        "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18, "K": 19, "Ca": 20,
        "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30,
        "Ga": 31, "Ge": 32, "As": 33, "Se": 34, "Br": 35, "Kr": 36, "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40,
        "Nb": 41, "Mo": 42, "Tc": 43, "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48, "In": 49, "Sn": 50,
        "Sb": 51, "Te": 52, "I": 53, "Xe": 54, "Cs": 55, "Ba": 56, "La": 57, "Ce": 58, "Pr": 59, "Nd": 60,
        "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64, "Tb": 65, "Dy": 66, "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70,
        "Lu": 71, "Hf": 72, "Ta": 73, "W": 74, "Re": 75, "Os": 76, "Ir": 77, "Pt": 78, "Au": 79, "Hg": 80,
        "Tl": 81, "Pb": 82, "Bi": 83, "Po": 84, "At": 85, "Rn": 86, "Fr": 87, "Ra": 88, "Ac": 89, "Th": 90,
        "Pa": 91, "U": 92, "Np": 93, "Pu": 94, "Am": 95, "Cm": 96, "Bk": 97, "Cf": 98, "Es": 99, "Fm": 100,
        "Md": 101, "No": 102, "Lr": 103, "Rf": 104, "Db": 105, "Sg": 106, "Bh": 107, "Hs": 108, "Mt": 109, "Ds": 110,
        "Rg": 111, "Cn": 112, "Nh": 113, "Fl": 114, "Mc": 115, "Lv": 116, "Ts": 117, "Og": 118,
    ]

    private static func atomicNumber(for symbol: String) -> Int {
        guard let first = symbol.first else { return 0 }
        let key = first.uppercased() + symbol.dropFirst().lowercased()
        return atomicNumbers[key] ?? 0
    }
}
