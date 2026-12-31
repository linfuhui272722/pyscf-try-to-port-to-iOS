// ResonanceDiagrams.swift
//
// Graphical 2D Lewis and skeletal (键线式) resonance structure diagrams,
// contribution bar chart, and average resonance-hybrid bond-order visualization
// for EzReson WFRT. Pure SwiftUI Canvas (iOS 15.6+).

import SwiftUI

enum ResonancePalette {
    static let colors: [Color] = [
        Color(red: 0.18, green: 0.49, blue: 0.96), // #1 blue
        Color(red: 0.95, green: 0.47, blue: 0.16), // #2 orange
        Color(red: 0.11, green: 0.69, blue: 0.58), // #3 teal
        Color(red: 0.58, green: 0.34, blue: 0.89), // #4 purple
        Color(red: 0.91, green: 0.29, blue: 0.48), // #5 rose
        Color(red: 0.28, green: 0.72, blue: 0.28), // #6 green
        Color(red: 0.92, green: 0.69, blue: 0.12), // #7 amber
        Color(red: 0.34, green: 0.40, blue: 0.82), // #8 indigo
    ]

    static func color(forRank rank: Int) -> Color {
        guard rank >= 1 else { return .secondary }
        return colors[(rank - 1) % colors.count]
    }

    static func elementColor(_ symbol: String) -> Color {
        switch symbol.uppercased() {
        case "O": return Color(red: 0.92, green: 0.22, blue: 0.22)
        case "N": return Color(red: 0.20, green: 0.42, blue: 0.92)
        case "S": return Color(red: 0.82, green: 0.68, blue: 0.10)
        case "F": return Color(red: 0.18, green: 0.72, blue: 0.32)
        case "CL": return Color(red: 0.12, green: 0.68, blue: 0.22)
        case "BR": return Color(red: 0.65, green: 0.18, blue: 0.18)
        case "P": return Color(red: 0.92, green: 0.50, blue: 0.12)
        case "B": return Color(red: 0.88, green: 0.48, blue: 0.56)
        case "H": return Color.secondary
        default: return Color.primary
        }
    }
}

/// Skeletal-formula visibility helper.
/// Organic molecules (>= 2 carbons or any C–C bond) render in ChemDraw-style
/// skeletal mode: C–H hydrogens are hidden and carbon vertices show no "C" label.
private struct SkeletalVisibility {
    let isOrganicSkeletal: Bool
    let visibleAtoms: [ResonanceLayoutAtom]
    let visibleAtomIds: Set<Int>
    let hiddenLabelIds: Set<Int>
    let cumuleneDotIds: Set<Int>
    let atomByIdx: [Int: ResonanceLayoutAtom]

    init(atoms: [ResonanceLayoutAtom], skeletonBonds: [ResonanceBondPair]) {
        let map = Dictionary(uniqueKeysWithValues: atoms.map { ($0.index, $0) })
        self.atomByIdx = map

        var neighborsByAtom: [Int: [Int]] = [:]
        var hasCCBond = false
        for b in skeletonBonds {
            neighborsByAtom[b.i, default: []].append(b.j)
            neighborsByAtom[b.j, default: []].append(b.i)
            let s1 = map[b.i]?.symbol.uppercased() ?? ""
            let s2 = map[b.j]?.symbol.uppercased() ?? ""
            if s1 == "C" && s2 == "C" {
                hasCCBond = true
            }
        }

        let carbonCount = atoms.filter { $0.symbol.uppercased() == "C" }.count
        let organic = hasCCBond || carbonCount >= 2
        self.isOrganicSkeletal = organic

        var vis: [ResonanceLayoutAtom] = []
        var visIds = Set<Int>()
        var hiddenLabels = Set<Int>()

        for atom in atoms {
            let sym = atom.symbol.uppercased()
            let nbrs = neighborsByAtom[atom.index] ?? []
            if organic && sym == "H" && !atom.inSubsystem {
                // Hide H atoms bonded solely to carbon (skeletal formula convention)
                let allCarbon = !nbrs.isEmpty && nbrs.allSatisfy { map[$0]?.symbol.uppercased() == "C" }
                if allCarbon {
                    continue
                }
            }
            vis.append(atom)
            visIds.insert(atom.index)

            if organic && sym == "C" {
                // Hide "C" label at any carbon vertex bonded to at least one heavy atom
                let heavyNbrs = nbrs.filter { (map[$0]?.symbol.uppercased() ?? "") != "H" }
                if !heavyNbrs.isEmpty {
                    hiddenLabels.insert(atom.index)
                }
            }
        }

        // Detect linear sp-hybridized skeletal carbons (e.g. allenes C=C=C, cumulenes
        // C=C=C=C, ketenes C=C=O, linear alkynes) where two collinear bonds meet (~180°).
        // Per IUPAC / ChemDraw skeletal convention, draw a solid central dot (•) so
        // adjacent collinear double bonds are visually separated as "= • =".
        var linearDots = Set<Int>()
        for idx in hiddenLabels {
            guard let center = map[idx] else { continue }
            let nbrs = (neighborsByAtom[idx] ?? []).filter { visIds.contains($0) && (map[$0]?.symbol.uppercased() ?? "") != "H" }
            guard nbrs.count == 2, let n1 = map[nbrs[0]], let n2 = map[nbrs[1]] else { continue }
            let v1x = n1.x - center.x, v1y = n1.y - center.y
            let v2x = n2.x - center.x, v2y = n2.y - center.y
            let l1 = hypot(v1x, v1y), l2 = hypot(v2x, v2y)
            guard l1 > 1e-4 && l2 > 1e-4 else { continue }
            let cosTheta = (v1x * v2x + v1y * v2y) / (l1 * l2)
            if cosTheta < -0.94 {
                linearDots.insert(idx)
            }
        }

        // Safety fallback if everything got filtered
        if vis.isEmpty {
            self.visibleAtoms = atoms
            self.visibleAtomIds = Set(atoms.map { $0.index })
            self.hiddenLabelIds = []
            self.cumuleneDotIds = []
        } else {
            self.visibleAtoms = vis
            self.visibleAtomIds = visIds
            self.hiddenLabelIds = hiddenLabels
            self.cumuleneDotIds = linearDots
        }
    }

    func showsLabel(for atomIndex: Int) -> Bool {
        visibleAtomIds.contains(atomIndex) && !hiddenLabelIds.contains(atomIndex)
    }

    func showsCumuleneDot(for atomIndex: Int) -> Bool {
        cumuleneDotIds.contains(atomIndex)
    }

    func trimRadius(for atomIndex: Int, fontSize: CGFloat) -> CGFloat {
        if cumuleneDotIds.contains(atomIndex) {
            return 5.4
        }
        guard showsLabel(for: atomIndex) else { return 0 }
        let symLen = atomByIdx[atomIndex]?.symbol.count ?? 1
        return symLen > 1 ? fontSize * 0.85 : fontSize * 0.68
    }
}

/// Stacked horizontal contribution bar showing relative weights of the top
/// resonance limiting structures at a glance.
struct ResonanceContributionChart: View {
    let result: ResonanceResult

    private var slices: [(label: String, weight: Double, color: Color)] {
        let top = Array(result.structures.prefix(5))
        var out = top.map { s in
            (label: "#\(s.rank)", weight: max(0, s.weight), color: ResonancePalette.color(forRank: s.rank))
        }
        let sumTop = out.reduce(0) { $0 + $1.weight }
        let rest = max(0, 1.0 - sumTop)
        if rest > 0.005 {
            out.append((label: L("results.resonance.other"), weight: rest, color: Color.secondary.opacity(0.35)))
        }
        return out
    }

    var body: some View {
        let items = slices
        let total = max(items.reduce(0) { $0 + $1.weight }, 1e-6)
        VStack(alignment: .leading, spacing: 8) {
            Text(L("results.resonance.distribution"))
                .font(.subheadline.bold())

            GeometryReader { geo in
                let width = max(geo.size.width, 1)
                HStack(spacing: 1.5) {
                    ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                        let frac = item.weight / total
                        if frac > 0.008 {
                            Rectangle()
                                .fill(item.color)
                                .frame(width: max(2, width * CGFloat(frac)))
                        }
                    }
                }
                .frame(height: 18)
                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            }
            .frame(height: 18)

            // Compact wrapping legend strip
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                        HStack(spacing: 4) {
                            Circle()
                                .fill(item.color)
                                .frame(width: 8, height: 8)
                            Text(String(format: "%@ %.1f%%", item.label, item.weight * 100.0))
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.primary)
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(
                            Capsule()
                                .fill(Color(.tertiarySystemGroupedBackground))
                        )
                    }
                }
            }
        }
    }
}

/// 2D resonance hybrid diagram displaying average bond orders directly on the molecule.
struct ResonanceHybridSection: View {
    let result: ResonanceResult
    @State private var showZoom = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(L("results.resonance.hybrid"))
                    .font(.subheadline.bold())
                Spacer()
                Image(systemName: "arrow.up.left.and.arrow.down.right")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            ResonanceHybridCanvas(result: result)
                .frame(height: 210)
                .frame(maxWidth: .infinity)
                .background(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill(Color(.tertiarySystemGroupedBackground))
                )
                .contentShape(Rectangle())
                .onTapGesture { showZoom = true }
            Text(L("results.resonance.hybridHint"))
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .sheet(isPresented: $showZoom) {
            ResonanceHybridZoomSheet(result: result)
        }
    }
}

private struct ResonanceHybridZoomSheet: View {
    let result: ResonanceResult
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationView {
            VStack(spacing: 16) {
                ResonanceHybridCanvas(result: result, zoomScale: 1.45)
                    .frame(maxWidth: .infinity, minHeight: 340, maxHeight: 480)
                    .background(
                        RoundedRectangle(cornerRadius: 16, style: .continuous)
                            .fill(Color(.secondarySystemGroupedBackground))
                    )
                    .padding(.horizontal)

                Text(L("results.resonance.hybridHint"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .padding(.horizontal)

                Spacer()
            }
            .padding(.top, 12)
            .navigationTitle(L("results.resonance.hybrid"))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button { dismiss() } label: {
                        Image(systemName: "xmark.circle.fill")
                            .foregroundStyle(.secondary)
                    }
                }
            }
        }
    }
}

private struct ResonanceHybridCanvas: View {
    let result: ResonanceResult
    var zoomScale: CGFloat = 1.0
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        Canvas { context, size in
            let atoms = result.layoutAtoms
            guard !atoms.isEmpty else { return }

            let vis = SkeletalVisibility(atoms: atoms, skeletonBonds: result.skeletonBonds)
            let pad: CGFloat = (vis.isOrganicSkeletal ? 36 : 30) * zoomScale
            let points = mappedPoints(atoms: vis.visibleAtoms, size: size, padding: pad)
            let centroid = computeCentroid(points: points)
            let boByPair = Dictionary(
                uniqueKeysWithValues: result.bondOrders.map { (ResonanceBondPair(i: $0.i, j: $0.j), $0) }
            )
            let skelSet = Set(result.skeletonBonds)

            // 1. Draw σ-skeleton bonds with thickness proportional to average bond order
            for bond in result.skeletonBonds {
                guard let p1 = points[bond.i], let p2 = points[bond.j] else { continue }
                let f1: CGFloat = ((vis.atomByIdx[bond.i]?.inSubsystem ?? false) ? 13.5 : 10.5) * zoomScale
                let f2: CGFloat = ((vis.atomByIdx[bond.j]?.inSubsystem ?? false) ? 13.5 : 10.5) * zoomScale
                let t1 = vis.trimRadius(for: bond.i, fontSize: f1)
                let t2 = vis.trimRadius(for: bond.j, fontSize: f2)
                let (q1, q2) = trimmedSegment(p1: p1, p2: p2, trim1: t1, trim2: t2)

                let entry = boByPair[bond]
                let bo = entry?.totalOrder ?? 1.0
                let extraOrder = result.isPiSubsystem ? (entry?.resonanceOrder ?? 0.0) : max(0.0, bo - 1.0)
                let isActiveBond = entry != nil && (result.isPiSubsystem ? (entry!.resonanceOrder >= 0.05) : true)
                let lineColor: Color = isActiveBond
                    ? Color(red: 0.18, green: 0.49, blue: 0.96).opacity(min(1.0, 0.48 + min(bo, 2.0) * 0.26))
                    : Color.primary.opacity(0.60)
                let touchesCumulene = vis.showsCumuleneDot(for: bond.i) || vis.showsCumuleneDot(for: bond.j)
                let skeletalPair = !vis.showsLabel(for: bond.i) && !vis.showsLabel(for: bond.j) && !touchesCumulene

                if extraOrder >= 1.25 {
                    drawTripleBond(
                        context: &context, p1: q1, p2: q2,
                        baseWidth: 1.8,
                        accentWidth: CGFloat(1.3 + min(extraOrder - 1.0, 1.0) * 1.1),
                        offset: 4.0,
                        baseColor: Color.primary.opacity(0.72),
                        accentColor: lineColor,
                        dashedOuter: extraOrder < 1.65
                    )
                } else if extraOrder > 0.15 {
                    drawDoubleBond(
                        context: &context, p1: q1, p2: q2,
                        baseWidth: 2.0,
                        accentWidth: CGFloat(1.2 + min(extraOrder, 1.0) * 1.6),
                        offset: skeletalPair ? 5.0 : 3.4,
                        baseColor: Color.primary.opacity(0.72),
                        accentColor: lineColor,
                        dashedAccent: extraOrder < 0.45,
                        inwardCentroid: skeletalPair ? centroid : nil
                    )
                } else {
                    var path = Path()
                    path.move(to: q1)
                    path.addLine(to: q2)
                    let isPartial = isActiveBond && !result.isPiSubsystem && bo < 0.85
                    context.stroke(path, with: .color(lineColor),
                                   style: StrokeStyle(lineWidth: isPartial ? 2.1 : 2.0, lineCap: .round))
                }

                // Draw bond-order badge on bonds in the resonance subsystem
                if let entry = boByPair[bond], entry.resonanceOrder >= 0.05 {
                    let mid = CGPoint(x: (p1.x + p2.x) * 0.5, y: (p1.y + p2.y) * 0.5)
                    let badgePos = outwardOffsetPoint(mid: mid, p1: p1, p2: p2, centroid: centroid,
                                                      distance: skeletalPair ? 13.0 : 0.0)
                    let pillRect = CGRect(x: badgePos.x - 15, y: badgePos.y - 7.5, width: 30, height: 15)
                    let pill = Path(roundedRect: pillRect, cornerRadius: 4.5)
                    let bg: Color = colorScheme == .dark ? Color(white: 0.15) : Color.white
                    context.fill(pill, with: .color(bg.opacity(0.92)))
                    context.stroke(pill, with: .color(lineColor.opacity(0.75)), lineWidth: 0.8)
                    let txt = context.resolve(
                        Text(String(format: "%.2f", bo))
                            .font(.system(size: 9.0, weight: .semibold, design: .monospaced))
                            .foregroundColor(lineColor)
                    )
                    context.draw(txt, at: badgePos, anchor: .center)
                }
            }

            // 2. Weak non-bonded resonance couplings (dashed)
            for entry in result.bondOrders where !entry.bonded && entry.resonanceOrder >= 0.08 {
                let pair = ResonanceBondPair(i: entry.i, j: entry.j)
                if skelSet.contains(pair) { continue }
                guard let p1 = points[pair.i], let p2 = points[pair.j] else { continue }
                let t1 = vis.trimRadius(for: pair.i, fontSize: 13.5)
                let t2 = vis.trimRadius(for: pair.j, fontSize: 13.5)
                let (q1, q2) = trimmedSegment(p1: p1, p2: p2, trim1: t1, trim2: t2)
                var path = Path()
                path.move(to: q1)
                path.addLine(to: q2)
                context.stroke(
                    path,
                    with: .color(Color.orange.opacity(0.55)),
                    style: StrokeStyle(lineWidth: 1.4, lineCap: .round, dash: [4, 3])
                )
            }

            // 3. Draw visible atom labels (NO circles) and average formal charges
            for (idx, pt) in points {
                guard let atom = vis.atomByIdx[idx] else { continue }
                if vis.showsLabel(for: idx) {
                    drawAtomLabel(
                        context: &context,
                        symbol: atom.symbol,
                        at: pt,
                        inSubsystem: atom.inSubsystem,
                        fontSize: (atom.inSubsystem ? 13.5 : 10.5) * zoomScale
                    )
                } else if vis.showsCumuleneDot(for: idx) {
                    let dr: CGFloat = 3.1 * zoomScale
                    context.fill(
                        Path(ellipseIn: CGRect(x: pt.x - dr, y: pt.y - dr, width: dr * 2, height: dr * 2)),
                        with: .color(Color.primary)
                    )
                }
                if atom.inSubsystem && abs(atom.formalCharge) >= 0.08 {
                    let signStr = atom.formalCharge > 0 ? "+" : "−"
                    let txt = String(format: "%@%.2f", signStr, abs(atom.formalCharge))
                    let offX: CGFloat = vis.showsLabel(for: idx) ? 16 : 11
                    let offY: CGFloat = vis.showsLabel(for: idx) ? -12 : -9
                    drawFormalChargePill(
                        context: &context,
                        text: txt,
                        positive: atom.formalCharge > 0,
                        at: CGPoint(x: pt.x + offX, y: pt.y + offY),
                        darkMode: colorScheme == .dark
                    )
                }
            }
        }
    }
}

/// Horizontal scrollable strip of 2D resonance limiting-structure cards separated by ⟷ arrows.
struct ResonanceStructureCarousel: View {
    let result: ResonanceResult
    @State private var selectedIndex: Int? = nil

    private var featured: [ResonanceStructure] {
        let significant = result.structures.filter { $0.weightPercent >= 0.5 }
        let base = significant.isEmpty ? Array(result.structures.prefix(3)) : significant
        return Array(base.prefix(12))
    }

    private var isZoomPresented: Binding<Bool> {
        Binding(
            get: { selectedIndex != nil },
            set: { if !$0 { selectedIndex = nil } }
        )
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(L("results.resonance.topStructures"))
                .font(.subheadline.bold())

            ScrollView(.horizontal, showsIndicators: true) {
                HStack(spacing: 6) {
                    let list = featured
                    ForEach(Array(list.enumerated()), id: \.element.id) { idx, item in
                        ResonanceStructureCard(result: result, structure: item)
                            .contentShape(Rectangle())
                            .onTapGesture {
                                selectedIndex = idx
                            }
                        if idx < list.count - 1 {
                            Text("⟷")
                                .font(.system(size: 18, weight: .semibold))
                                .foregroundStyle(.secondary)
                                .padding(.horizontal, 1)
                        }
                    }
                }
                .padding(.vertical, 4)
            }

            Text(L("results.resonance.legend"))
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
        .sheet(isPresented: isZoomPresented) {
            if let idx = selectedIndex, !result.structures.isEmpty {
                ResonanceStructureZoomSheet(
                    result: result,
                    initialIndex: min(max(idx, 0), result.structures.count - 1)
                )
            }
        }
    }
}

private struct ResonanceStructureZoomSheet: View {
    let result: ResonanceResult
    @State private var currentIndex: Int
    @Environment(\.dismiss) private var dismiss

    init(result: ResonanceResult, initialIndex: Int) {
        self.result = result
        self._currentIndex = State(initialValue: initialIndex)
    }

    private var structure: ResonanceStructure {
        let clamped = min(max(currentIndex, 0), max(result.structures.count - 1, 0))
        return result.structures[clamped]
    }

    private var accent: Color {
        ResonancePalette.color(forRank: structure.rank)
    }

    var body: some View {
        NavigationView {
            VStack(spacing: 14) {
                HStack(spacing: 10) {
                    Text("#\(structure.rank)")
                        .font(.system(size: 14, weight: .bold, design: .rounded))
                        .foregroundColor(.white)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .background(Capsule().fill(accent))

                    Text(String(format: "%.1f%%", structure.weightPercent))
                        .font(.system(size: 22, weight: .bold, design: .rounded).monospacedDigit())

                    Spacer()

                    HStack(spacing: 12) {
                        Button {
                            if currentIndex > 0 { currentIndex -= 1 }
                        } label: {
                            Image(systemName: "chevron.left.circle.fill")
                                .font(.title2)
                                .foregroundStyle(currentIndex > 0 ? Color.accentColor : Color.secondary.opacity(0.35))
                        }
                        .disabled(currentIndex <= 0)

                        Text("\(currentIndex + 1) / \(result.structures.count)")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)

                        Button {
                            if currentIndex < result.structures.count - 1 { currentIndex += 1 }
                        } label: {
                            Image(systemName: "chevron.right.circle.fill")
                                .font(.title2)
                                .foregroundStyle(currentIndex < result.structures.count - 1 ? Color.accentColor : Color.secondary.opacity(0.35))
                        }
                        .disabled(currentIndex >= result.structures.count - 1)
                    }
                }
                .padding(.horizontal)

                ResonanceLewisCanvas(result: result, structure: structure, accent: accent, zoomScale: 1.55)
                    .frame(maxWidth: .infinity, minHeight: 340, maxHeight: 460)
                    .background(
                        RoundedRectangle(cornerRadius: 16, style: .continuous)
                            .fill(Color(.secondarySystemGroupedBackground))
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 16, style: .continuous)
                            .stroke(accent.opacity(0.45), lineWidth: 1.4)
                    )
                    .padding(.horizontal)

                VStack(alignment: .leading, spacing: 6) {
                    Text(structure.label)
                        .font(.subheadline.monospaced())
                        .foregroundStyle(.primary)
                        .fixedSize(horizontal: false, vertical: true)

                    HStack(spacing: 16) {
                        Text(String(format: "ΔE %.2f kcal/mol", structure.relativeEnergyKcal))
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                        Text(String(format: "P %.4f", structure.projection))
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                        Spacer()
                    }
                }
                .padding(.horizontal)

                Text(L("results.resonance.legend"))
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .padding(.horizontal)

                Spacer()
            }
            .padding(.top, 12)
            .navigationTitle(L("results.resonance.topStructures"))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button { dismiss() } label: {
                        Image(systemName: "xmark.circle.fill")
                            .foregroundStyle(.secondary)
                    }
                }
            }
        }
    }
}

private struct ResonanceStructureCard: View {
    let result: ResonanceResult
    let structure: ResonanceStructure

    private var accent: Color {
        ResonancePalette.color(forRank: structure.rank)
    }

    var body: some View {
        VStack(spacing: 6) {
            HStack {
                Text("#\(structure.rank)")
                    .font(.system(size: 11, weight: .bold, design: .rounded))
                    .foregroundColor(.white)
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2)
                    .background(Capsule().fill(accent))
                Spacer()
                Text(String(format: "%.1f%%", structure.weightPercent))
                    .font(.system(size: 15, weight: .bold, design: .rounded).monospacedDigit())
                    .foregroundStyle(structure.weightPercent >= 10 ? .primary : .secondary)
            }

            ResonanceLewisCanvas(result: result, structure: structure, accent: accent)
                .frame(width: 152, height: 126)

            // Contribution mini bar
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Capsule().fill(Color.secondary.opacity(0.18))
                    Capsule()
                        .fill(accent)
                        .frame(width: max(2, geo.size.width * CGFloat(max(0, min(1, structure.weight)))))
                }
            }
            .frame(height: 5)

            HStack {
                Text(String(format: "ΔE %.1f", structure.relativeEnergyKcal))
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                Spacer()
                Text(String(format: "P %.3f", structure.projection))
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
        }
        .padding(10)
        .frame(width: 172)
        .background(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .fill(Color(.tertiarySystemGroupedBackground))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .stroke(structure.weightPercent >= 10 ? accent.opacity(0.55) : Color.secondary.opacity(0.16),
                        lineWidth: structure.weightPercent >= 10 ? 1.5 : 0.8)
        )
    }
}

private struct ResonanceLewisCanvas: View {
    let result: ResonanceResult
    let structure: ResonanceStructure
    let accent: Color
    var zoomScale: CGFloat = 1.0

    var body: some View {
        Canvas { context, size in
            let atoms = result.layoutAtoms
            guard !atoms.isEmpty else { return }

            let vis = SkeletalVisibility(atoms: atoms, skeletonBonds: result.skeletonBonds)
            let pad: CGFloat = (vis.isOrganicSkeletal ? 22 : 24) * zoomScale
            let points = mappedPoints(atoms: vis.visibleAtoms, size: size, padding: pad)
            let centroid = computeCentroid(points: points)
            let skelSet = Set(result.skeletonBonds)
            var bondCounts: [ResonanceBondPair: Int] = [:]
            for b in structure.bonds {
                bondCounts[b, default: 0] += 1
            }
            let halfSet = Set(structure.halfBonds)
            var lpCounts: [Int: Int] = [:]
            for lpIdx in structure.lonePairs {
                lpCounts[lpIdx, default: 0] += 1
            }
            var radCounts: [Int: Int] = [:]
            for rIdx in structure.radicals {
                radCounts[rIdx, default: 0] += 1
            }

            // Build neighbor positions for outward lone-pair / charge placement
            var neighbors: [Int: [CGPoint]] = [:]
            for b in result.skeletonBonds {
                if let p1 = points[b.i], let p2 = points[b.j] {
                    neighbors[b.i, default: []].append(p2)
                    neighbors[b.j, default: []].append(p1)
                }
            }
            for (b, _) in bondCounts where !skelSet.contains(b) {
                if let p1 = points[b.i], let p2 = points[b.j] {
                    neighbors[b.i, default: []].append(p2)
                    neighbors[b.j, default: []].append(p1)
                }
            }

            // 1. Draw σ-skeleton bonds (single / 1.5 / double / 2.5 / triple)
            for bond in result.skeletonBonds {
                guard let p1 = points[bond.i], let p2 = points[bond.j] else { continue }
                let f1: CGFloat = ((vis.atomByIdx[bond.i]?.inSubsystem ?? false) ? 12.5 : 9.5) * zoomScale
                let f2: CGFloat = ((vis.atomByIdx[bond.j]?.inSubsystem ?? false) ? 12.5 : 9.5) * zoomScale
                let t1 = vis.trimRadius(for: bond.i, fontSize: f1)
                let t2 = vis.trimRadius(for: bond.j, fontSize: f2)
                let (q1, q2) = trimmedSegment(p1: p1, p2: p2, trim1: t1, trim2: t2)
                let touchesCumulene = vis.showsCumuleneDot(for: bond.i) || vis.showsCumuleneDot(for: bond.j)
                let skeletalPair = !vis.showsLabel(for: bond.i) && !vis.showsLabel(for: bond.j) && !touchesCumulene

                let rawCount = bondCounts[bond] ?? 0
                let hasHalf = halfSet.contains(bond)
                let isSub = (vis.atomByIdx[bond.i]?.inSubsystem ?? false) && (vis.atomByIdx[bond.j]?.inSubsystem ?? false)
                // Total integer bond order: in legacy pi-only mode, skeleton adds +1 sigma;
                // in unified general NRT mode (isPiSubsystem == false), rawCount IS the total bond order.
                let totalFull = result.isPiSubsystem ? (1 + rawCount) : rawCount

                if totalFull >= 3 || (totalFull == 2 && hasHalf) {
                    drawTripleBond(
                        context: &context, p1: q1, p2: q2,
                        baseWidth: 1.7,
                        accentWidth: 2.0,
                        offset: 3.7,
                        baseColor: Color.primary.opacity(0.75),
                        accentColor: accent,
                        dashedOuter: totalFull < 3
                    )
                } else if totalFull == 2 || (totalFull == 1 && hasHalf) {
                    drawDoubleBond(
                        context: &context, p1: q1, p2: q2,
                        baseWidth: 1.9,
                        accentWidth: 2.1,
                        offset: skeletalPair ? 4.8 : 3.2,
                        baseColor: Color.primary.opacity(0.75),
                        accentColor: accent,
                        dashedAccent: totalFull < 2,
                        inwardCentroid: skeletalPair ? centroid : nil
                    )
                } else if totalFull == 1 {
                    var path = Path()
                    path.move(to: q1)
                    path.addLine(to: q2)
                    let col: Color
                    let lw: CGFloat
                    if !result.isPiSubsystem && isSub {
                        col = vis.isOrganicSkeletal ? Color.primary.opacity(0.78) : accent
                        lw = vis.isOrganicSkeletal ? 1.85 : 2.15
                    } else {
                        col = vis.isOrganicSkeletal
                            ? Color.primary.opacity(isSub ? 0.72 : 0.45)
                            : Color.secondary.opacity(isSub ? 0.55 : 0.35)
                        lw = vis.isOrganicSkeletal ? 1.8 : (isSub ? 1.5 : 1.1)
                    }
                    context.stroke(path, with: .color(col),
                                   style: StrokeStyle(lineWidth: lw, lineCap: .round))
                } else if hasHalf {
                    var path = Path()
                    path.move(to: q1)
                    path.addLine(to: q2)
                    context.stroke(path, with: .color(accent.opacity(0.85)),
                                   style: StrokeStyle(lineWidth: 1.9, lineCap: .round, dash: [4, 2.5]))
                } else if isSub {
                    // Ionic / no-bond pair inside active resonance subsystem (e.g. S2+ ... F- in SF6):
                    // draw a very faint dotted geometric guide so molecular shape stays clear.
                    var path = Path()
                    path.move(to: q1)
                    path.addLine(to: q2)
                    context.stroke(path, with: .color(Color.secondary.opacity(0.22)),
                                   style: StrokeStyle(lineWidth: 1.0, lineCap: .round, dash: [2.5, 3.0]))
                } else {
                    var path = Path()
                    path.move(to: q1)
                    path.addLine(to: q2)
                    let col = vis.isOrganicSkeletal ? Color.primary.opacity(0.45) : Color.secondary.opacity(0.30)
                    context.stroke(path, with: .color(col),
                                   style: StrokeStyle(lineWidth: vis.isOrganicSkeletal ? 1.8 : 1.1, lineCap: .round))
                }
            }

            // 2. Draw non-bonded / long-range π pairs as dashed lines
            for (bond, _) in bondCounts where !skelSet.contains(bond) {
                guard let p1 = points[bond.i], let p2 = points[bond.j] else { continue }
                let t1 = vis.trimRadius(for: bond.i, fontSize: 12.5)
                let t2 = vis.trimRadius(for: bond.j, fontSize: 12.5)
                let (q1, q2) = trimmedSegment(p1: p1, p2: p2, trim1: t1, trim2: t2)
                var path = Path()
                path.move(to: q1)
                path.addLine(to: q2)
                context.stroke(
                    path,
                    with: .color(accent.opacity(0.8)),
                    style: StrokeStyle(lineWidth: 1.7, lineCap: .round, dash: [4, 3])
                )
            }

            // 3. Draw lone pairs (•• or two fanned •• pairs) pointing away from neighbors
            for (lpIdx, count) in lpCounts {
                guard let center = points[lpIdx] else { continue }
                let (dx, dy) = outwardDirection(from: center, neighbors: neighbors[lpIdx] ?? [])
                let hasLabel = vis.showsLabel(for: lpIdx)
                let dist: CGFloat = (hasLabel ? 12.0 : 7.5) * zoomScale
                let spread: CGFloat = 2.8 * zoomScale
                let angles: [CGFloat] = count >= 2 ? [-0.90, 0.90] : [0.0]
                for ang in angles {
                    let c = cos(ang)
                    let sn = sin(ang)
                    let rdx = dx * c - dy * sn
                    let rdy = dx * sn + dy * c
                    let nx = -rdy
                    let ny = rdx
                    let d1 = CGPoint(x: center.x + rdx * dist + nx * spread, y: center.y + rdy * dist + ny * spread)
                    let d2 = CGPoint(x: center.x + rdx * dist - nx * spread, y: center.y + rdy * dist - ny * spread)
                    let r: CGFloat = 2.2
                    context.fill(Path(ellipseIn: CGRect(x: d1.x - r, y: d1.y - r, width: r * 2, height: r * 2)),
                                 with: .color(accent))
                    context.fill(Path(ellipseIn: CGRect(x: d2.x - r, y: d2.y - r, width: r * 2, height: r * 2)),
                                 with: .color(accent))
                }
            }

            // 3b. Draw unpaired radical electrons (•) in bright amber
            for (rIdx, rCount) in radCounts {
                guard let center = points[rIdx] else { continue }
                let (dx, dy) = outwardDirection(from: center, neighbors: neighbors[rIdx] ?? [])
                let hasLabel = vis.showsLabel(for: rIdx)
                let dist: CGFloat = hasLabel ? 12.0 : 8.0
                let hasLP = (lpCounts[rIdx] ?? 0) > 0
                let baseAngles: [CGFloat] = rCount >= 2 ? [-1.05, 1.05] : [hasLP ? 1.15 : 0.0]
                for ang in baseAngles {
                    let c = cos(ang)
                    let sn = sin(ang)
                    let rdx = dx * c - dy * sn
                    let rdy = dx * sn + dy * c
                    let pt = CGPoint(x: center.x + rdx * dist, y: center.y + rdy * dist)
                    let r: CGFloat = 2.8
                    context.fill(Path(ellipseIn: CGRect(x: pt.x - r, y: pt.y - r, width: r * 2, height: r * 2)),
                                 with: .color(Color(red: 0.98, green: 0.62, blue: 0.12)))
                }
            }

            // 4. Draw visible atom labels (NO circles) and integer formal charge badges
            for (idx, pt) in points {
                guard let atom = vis.atomByIdx[idx] else { continue }
                let hasLabel = vis.showsLabel(for: idx)
                if hasLabel {
                    drawAtomLabel(
                        context: &context,
                        symbol: atom.symbol,
                        at: pt,
                        inSubsystem: atom.inSubsystem,
                        fontSize: (atom.inSubsystem ? 12.5 : 9.5) * zoomScale
                    )
                } else if vis.showsCumuleneDot(for: idx) {
                    let dr: CGFloat = 2.8 * zoomScale
                    context.fill(
                        Path(ellipseIn: CGRect(x: pt.x - dr, y: pt.y - dr, width: dr * 2, height: dr * 2)),
                        with: .color(Color.primary)
                    )
                }
                if let q = structure.formalCharges[idx], q != 0 {
                    let text: String
                    if q == 1 { text = "+" }
                    else if q == -1 { text = "−" }
                    else if q > 1 { text = "\(q)+" }
                    else { text = "\(-q)−" }

                    let badgePt: CGPoint
                    if hasLabel {
                        badgePt = CGPoint(x: pt.x + 10.5, y: pt.y - 9.0)
                    } else {
                        // Place charge neatly outside the skeletal vertex
                        let (dx, dy) = outwardDirection(from: pt, neighbors: neighbors[idx] ?? [])
                        let hasDots = (lpCounts[idx] ?? 0) > 0 || (radCounts[idx] ?? 0) > 0
                        let dist: CGFloat = hasDots ? 15.5 : 9.5
                        badgePt = CGPoint(x: pt.x + dx * dist, y: pt.y + dy * dist)
                    }
                    drawFormalChargeBadge(
                        context: &context,
                        text: text,
                        positive: q > 0,
                        at: badgePt
                    )
                }
            }
        }
    }
}

// MARK: - Shared Drawing Helpers

private func mappedPoints(
    atoms: [ResonanceLayoutAtom],
    size: CGSize,
    padding: CGFloat
) -> [Int: CGPoint] {
    let xs = atoms.map { $0.x }
    let ys = atoms.map { $0.y }
    let minX = xs.min() ?? -1
    let maxX = xs.max() ?? 1
    let minY = ys.min() ?? -1
    let maxY = ys.max() ?? 1
    let spanX = max(maxX - minX, 0.25)
    let spanY = max(maxY - minY, 0.25)
    let availW = max(size.width - padding * 2, 10)
    let availH = max(size.height - padding * 2, 10)
    let scale = min(availW / spanX, availH / spanY)
    let midX = (minX + maxX) * 0.5
    let midY = (minY + maxY) * 0.5

    var out: [Int: CGPoint] = [:]
    for atom in atoms {
        let px = size.width * 0.5 + CGFloat((atom.x - midX)) * scale
        let py = size.height * 0.5 - CGFloat((atom.y - midY)) * scale
        out[atom.index] = CGPoint(x: px, y: py)
    }
    return out
}

private func computeCentroid(points: [Int: CGPoint]) -> CGPoint {
    guard !points.isEmpty else { return .zero }
    var sx: CGFloat = 0
    var sy: CGFloat = 0
    for p in points.values {
        sx += p.x
        sy += p.y
    }
    let n = CGFloat(points.count)
    return CGPoint(x: sx / n, y: sy / n)
}

private func trimmedSegment(
    p1: CGPoint,
    p2: CGPoint,
    trim1: CGFloat,
    trim2: CGFloat
) -> (CGPoint, CGPoint) {
    let vx = p2.x - p1.x
    let vy = p2.y - p1.y
    let len = hypot(vx, vy)
    guard len > 1e-4 else { return (p1, p2) }
    // Ensure we never invert the segment on very short bonds
    let maxTrim = len * 0.42
    let t1 = min(trim1, maxTrim)
    let t2 = min(trim2, maxTrim)
    let ux = vx / len
    let uy = vy / len
    return (
        CGPoint(x: p1.x + ux * t1, y: p1.y + uy * t1),
        CGPoint(x: p2.x - ux * t2, y: p2.y - uy * t2)
    )
}

private func outwardDirection(from center: CGPoint, neighbors: [CGPoint]) -> (CGFloat, CGFloat) {
    var dx: CGFloat = 0
    var dy: CGFloat = -1
    if !neighbors.isEmpty {
        var avgX: CGFloat = 0
        var avgY: CGFloat = 0
        for np in neighbors {
            let vx = np.x - center.x
            let vy = np.y - center.y
            let len = max(hypot(vx, vy), 1e-4)
            avgX += vx / len
            avgY += vy / len
        }
        let len = hypot(avgX, avgY)
        if len > 0.05 {
            dx = -avgX / len
            dy = -avgY / len
        }
    }
    return (dx, dy)
}

private func outwardOffsetPoint(
    mid: CGPoint,
    p1: CGPoint,
    p2: CGPoint,
    centroid: CGPoint,
    distance: CGFloat
) -> CGPoint {
    guard distance > 0.5 else { return mid }
    let vx = p2.x - p1.x
    let vy = p2.y - p1.y
    let len = max(hypot(vx, vy), 1e-4)
    var nx = -vy / len
    var ny = vx / len
    let toOutX = mid.x - centroid.x
    let toOutY = mid.y - centroid.y
    if toOutX * nx + toOutY * ny < 0 {
        nx = -nx
        ny = -ny
    }
    if hypot(toOutX, toOutY) < 2.0 {
        return mid
    }
    return CGPoint(x: mid.x + nx * distance, y: mid.y + ny * distance)
}

private func drawDoubleBond(
    context: inout GraphicsContext,
    p1: CGPoint,
    p2: CGPoint,
    baseWidth: CGFloat,
    accentWidth: CGFloat,
    offset: CGFloat,
    baseColor: Color,
    accentColor: Color,
    dashedAccent: Bool,
    inwardCentroid: CGPoint? = nil
) {
    let vx = p2.x - p1.x
    let vy = p2.y - p1.y
    let len = max(hypot(vx, vy), 1e-4)
    var nx = -vy / len
    var ny = vx / len

    // ChemDraw-style skeletal double bond: main outer σ-bond stays exact on p1–p2,
    // and the π-bond sits parallel on the inside (toward centroid) with slight end inset.
    if let centroid = inwardCentroid {
        let midX = (p1.x + p2.x) * 0.5
        let midY = (p1.y + p2.y) * 0.5
        let toInX = centroid.x - midX
        let toInY = centroid.y - midY
        let dot = toInX * nx + toInY * ny
        if abs(dot) > 2.0 {
            if dot < 0 {
                nx = -nx
                ny = -ny
            }
            var mainPath = Path()
            mainPath.move(to: p1)
            mainPath.addLine(to: p2)
            context.stroke(mainPath, with: .color(baseColor),
                           style: StrokeStyle(lineWidth: baseWidth, lineCap: .round))

            let inset = min(len * 0.16, 6.0)
            let ux = vx / len
            let uy = vy / len
            let ip1 = CGPoint(x: p1.x + ux * inset + nx * offset, y: p1.y + uy * inset + ny * offset)
            let ip2 = CGPoint(x: p2.x - ux * inset + nx * offset, y: p2.y - uy * inset + ny * offset)
            var innerPath = Path()
            innerPath.move(to: ip1)
            innerPath.addLine(to: ip2)
            if dashedAccent {
                context.stroke(innerPath, with: .color(accentColor),
                               style: StrokeStyle(lineWidth: accentWidth, lineCap: .round, dash: [4, 2.5]))
            } else {
                context.stroke(innerPath, with: .color(accentColor),
                               style: StrokeStyle(lineWidth: accentWidth, lineCap: .round))
            }
            return
        }
    }

    let ox = nx * offset
    let oy = ny * offset
    var path1 = Path()
    path1.move(to: CGPoint(x: p1.x + ox, y: p1.y + oy))
    path1.addLine(to: CGPoint(x: p2.x + ox, y: p2.y + oy))
    context.stroke(path1, with: .color(baseColor),
                   style: StrokeStyle(lineWidth: baseWidth, lineCap: .round))

    var path2 = Path()
    path2.move(to: CGPoint(x: p1.x - ox, y: p1.y - oy))
    path2.addLine(to: CGPoint(x: p2.x - ox, y: p2.y - oy))
    if dashedAccent {
        context.stroke(path2, with: .color(accentColor),
                       style: StrokeStyle(lineWidth: accentWidth, lineCap: .round, dash: [4, 2.5]))
    } else {
        context.stroke(path2, with: .color(accentColor),
                       style: StrokeStyle(lineWidth: accentWidth, lineCap: .round))
    }
}

private func drawTripleBond(
    context: inout GraphicsContext,
    p1: CGPoint,
    p2: CGPoint,
    baseWidth: CGFloat,
    accentWidth: CGFloat,
    offset: CGFloat,
    baseColor: Color,
    accentColor: Color,
    dashedOuter: Bool
) {
    let vx = p2.x - p1.x
    let vy = p2.y - p1.y
    let len = max(hypot(vx, vy), 1e-4)
    let nx = -vy / len * offset
    let ny = vx / len * offset

    var centerPath = Path()
    centerPath.move(to: p1)
    centerPath.addLine(to: p2)
    context.stroke(centerPath, with: .color(baseColor),
                   style: StrokeStyle(lineWidth: baseWidth, lineCap: .round))

    var topPath = Path()
    topPath.move(to: CGPoint(x: p1.x + nx, y: p1.y + ny))
    topPath.addLine(to: CGPoint(x: p2.x + nx, y: p2.y + ny))

    var botPath = Path()
    botPath.move(to: CGPoint(x: p1.x - nx, y: p1.y - ny))
    botPath.addLine(to: CGPoint(x: p2.x - nx, y: p2.y - ny))

    if dashedOuter {
        let style = StrokeStyle(lineWidth: accentWidth, lineCap: .round, dash: [4, 2.5])
        context.stroke(topPath, with: .color(accentColor), style: style)
        context.stroke(botPath, with: .color(accentColor), style: style)
    } else {
        let style = StrokeStyle(lineWidth: accentWidth, lineCap: .round)
        context.stroke(topPath, with: .color(accentColor), style: style)
        context.stroke(botPath, with: .color(accentColor), style: style)
    }
}

/// Draw clean text-only atom label with NO background circle.
private func drawAtomLabel(
    context: inout GraphicsContext,
    symbol: String,
    at pt: CGPoint,
    inSubsystem: Bool,
    fontSize: CGFloat
) {
    let textColor: Color = inSubsystem ? ResonancePalette.elementColor(symbol) : Color.secondary.opacity(0.82)
    let resolved = context.resolve(
        Text(symbol)
            .font(.system(size: fontSize, weight: inSubsystem ? .bold : .medium, design: .rounded))
            .foregroundColor(textColor)
    )
    context.draw(resolved, at: pt, anchor: .center)
}

private func drawFormalChargeBadge(
    context: inout GraphicsContext,
    text: String,
    positive: Bool,
    at pt: CGPoint
) {
    let badgeColor: Color = positive
        ? Color(red: 0.92, green: 0.30, blue: 0.22)
        : Color(red: 0.16, green: 0.48, blue: 0.96)
    let w: CGFloat = text.count > 1 ? 15.5 : 11.5
    let h: CGFloat = 11.5
    let rect = CGRect(x: pt.x - w * 0.5, y: pt.y - h * 0.5, width: w, height: h)
    let pill = Path(roundedRect: rect, cornerRadius: h * 0.5)
    context.fill(pill, with: .color(badgeColor))
    let resolved = context.resolve(
        Text(text)
            .font(.system(size: text.count > 1 ? 7.5 : 8.5, weight: .bold, design: .rounded))
            .foregroundColor(.white)
    )
    context.draw(resolved, at: pt, anchor: .center)
}

private func drawFormalChargePill(
    context: inout GraphicsContext,
    text: String,
    positive: Bool,
    at pt: CGPoint,
    darkMode: Bool
) {
    let tint: Color = positive
        ? Color(red: 0.94, green: 0.34, blue: 0.24)
        : Color(red: 0.22, green: 0.54, blue: 0.98)
    let rect = CGRect(x: pt.x - 16, y: pt.y - 6.5, width: 32, height: 13)
    let pill = Path(roundedRect: rect, cornerRadius: 4.5)
    let bg: Color = darkMode ? Color(white: 0.14) : Color.white
    context.fill(pill, with: .color(bg.opacity(0.92)))
    context.stroke(pill, with: .color(tint.opacity(0.85)), lineWidth: 0.8)
    let resolved = context.resolve(
        Text(text)
            .font(.system(size: 8.0, weight: .semibold, design: .monospaced))
            .foregroundColor(tint)
    )
    context.draw(resolved, at: pt, anchor: .center)
}
