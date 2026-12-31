// ResonanceDiagrams.swift
//
// Graphical 2D Lewis/skeletal resonance structure diagrams, contribution bar
// chart, and average resonance-hybrid bond-order visualization for EzReson WFRT.
// Uses pure SwiftUI Canvas so it runs smoothly on iOS 15.6+ with zero overhead.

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

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(L("results.resonance.hybrid"))
                .font(.subheadline.bold())
            ResonanceHybridCanvas(result: result)
                .frame(height: 190)
                .frame(maxWidth: .infinity)
                .background(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill(Color(.tertiarySystemGroupedBackground))
                )
            Text(L("results.resonance.hybridHint"))
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }
}

private struct ResonanceHybridCanvas: View {
    let result: ResonanceResult
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        Canvas { context, size in
            let atoms = result.layoutAtoms
            guard !atoms.isEmpty else { return }

            let pad: CGFloat = 30
            let points = mappedPoints(atoms: atoms, size: size, padding: pad)
            let atomByIdx = Dictionary(uniqueKeysWithValues: atoms.map { ($0.index, $0) })
            let boByPair = Dictionary(
                uniqueKeysWithValues: result.bondOrders.map { (ResonanceBondPair(i: $0.i, j: $0.j), $0) }
            )
            let skelSet = Set(result.skeletonBonds)

            // 1. Draw σ-skeleton bonds with thickness proportional to average bond order
            for bond in result.skeletonBonds {
                guard let p1 = points[bond.i], let p2 = points[bond.j] else { continue }
                let bo = boByPair[bond]?.totalOrder ?? 1.0
                let piBo = boByPair[bond]?.resonanceOrder ?? 0.0
                let lineColor: Color = piBo > 0.08
                    ? Color(red: 0.18, green: 0.49, blue: 0.96).opacity(min(1.0, 0.35 + piBo * 0.85))
                    : Color.secondary.opacity(0.45)

                if piBo >= 1.25 {
                    drawTripleBond(
                        context: &context, p1: p1, p2: p2,
                        baseWidth: 1.8,
                        accentWidth: CGFloat(1.3 + min(piBo - 1.0, 1.0) * 1.1),
                        offset: 4.0,
                        baseColor: Color.primary.opacity(0.60),
                        accentColor: lineColor,
                        dashedOuter: piBo < 1.65
                    )
                } else if piBo > 0.15 {
                    drawDoubleBond(
                        context: &context, p1: p1, p2: p2,
                        baseWidth: 2.0,
                        accentWidth: CGFloat(1.0 + min(piBo, 1.0) * 2.0),
                        offset: 3.4,
                        baseColor: Color.primary.opacity(0.55),
                        accentColor: lineColor,
                        dashedAccent: piBo < 0.45
                    )
                } else {
                    var path = Path()
                    path.move(to: p1)
                    path.addLine(to: p2)
                    context.stroke(path, with: .color(lineColor), lineWidth: 2.0)
                }

                // Draw bond-order badge on bonds in the resonance subsystem
                if let entry = boByPair[bond], entry.resonanceOrder >= 0.05 {
                    let mid = CGPoint(x: (p1.x + p2.x) * 0.5, y: (p1.y + p2.y) * 0.5)
                    let pillRect = CGRect(x: mid.x - 16, y: mid.y - 8, width: 32, height: 16)
                    let pill = Path(roundedRect: pillRect, cornerRadius: 5)
                    let bg: Color = colorScheme == .dark ? Color(white: 0.16) : Color.white
                    context.fill(pill, with: .color(bg.opacity(0.92)))
                    context.stroke(pill, with: .color(lineColor.opacity(0.8)), lineWidth: 0.8)
                    let txt = context.resolve(
                        Text(String(format: "%.2f", bo))
                            .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                            .foregroundColor(lineColor)
                    )
                    context.draw(txt, at: mid, anchor: .center)
                }
            }

            // 2. Weak non-bonded resonance couplings (dashed)
            for entry in result.bondOrders where !entry.bonded && entry.resonanceOrder >= 0.08 {
                let pair = ResonanceBondPair(i: entry.i, j: entry.j)
                if skelSet.contains(pair) { continue }
                guard let p1 = points[pair.i], let p2 = points[pair.j] else { continue }
                var path = Path()
                path.move(to: p1)
                path.addLine(to: p2)
                context.stroke(
                    path,
                    with: .color(Color.orange.opacity(0.55)),
                    style: StrokeStyle(lineWidth: 1.4, dash: [4, 3])
                )
            }

            // 3. Draw atom labels and average formal charges on top
            for (idx, pt) in points {
                guard let atom = atomByIdx[idx] else { continue }
                drawAtomLabel(
                    context: &context,
                    symbol: atom.symbol,
                    at: pt,
                    inSubsystem: atom.inSubsystem,
                    darkMode: colorScheme == .dark,
                    fontSize: atom.inSubsystem ? 13 : 10
                )
                if atom.inSubsystem && abs(atom.formalCharge) >= 0.08 {
                    let signStr = atom.formalCharge > 0 ? "+" : "−"
                    let txt = String(format: "%@%.2f", signStr, abs(atom.formalCharge))
                    drawFormalChargePill(
                        context: &context,
                        text: txt,
                        positive: atom.formalCharge > 0,
                        at: CGPoint(x: pt.x + 15, y: pt.y - 12),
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

    private var featured: [ResonanceStructure] {
        Array(result.structures.prefix(8))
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
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        Canvas { context, size in
            let atoms = result.layoutAtoms
            guard !atoms.isEmpty else { return }

            let pad: CGFloat = 24
            let points = mappedPoints(atoms: atoms, size: size, padding: pad)
            let atomByIdx = Dictionary(uniqueKeysWithValues: atoms.map { ($0.index, $0) })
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

            // Build neighbor positions for outward lone-pair placement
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
                let piCount = bondCounts[bond] ?? 0
                let hasHalf = halfSet.contains(bond)
                if result.isPiSubsystem && (piCount >= 2 || (piCount == 1 && hasHalf)) {
                    drawTripleBond(
                        context: &context, p1: p1, p2: p2,
                        baseWidth: 1.6,
                        accentWidth: 2.1,
                        offset: 3.7,
                        baseColor: Color.primary.opacity(0.65),
                        accentColor: accent,
                        dashedOuter: piCount < 2
                    )
                } else if result.isPiSubsystem && (piCount == 1 || hasHalf) {
                    drawDoubleBond(
                        context: &context, p1: p1, p2: p2,
                        baseWidth: 1.8,
                        accentWidth: 2.2,
                        offset: 3.1,
                        baseColor: Color.primary.opacity(0.65),
                        accentColor: accent,
                        dashedAccent: piCount == 0
                    )
                } else {
                    let isSub = (atomByIdx[bond.i]?.inSubsystem ?? false) && (atomByIdx[bond.j]?.inSubsystem ?? false)
                    var path = Path()
                    path.move(to: p1)
                    path.addLine(to: p2)
                    if !result.isPiSubsystem && piCount >= 1 {
                        context.stroke(path, with: .color(accent), lineWidth: 2.4)
                    } else if !result.isPiSubsystem && hasHalf {
                        context.stroke(path, with: .color(accent.opacity(0.85)), style: StrokeStyle(lineWidth: 2.0, dash: [4, 2.5]))
                    } else {
                        let col = Color.secondary.opacity(isSub ? 0.35 : 0.25)
                        context.stroke(path, with: .color(col), lineWidth: isSub ? 1.2 : 1.0)
                    }
                }
            }

            // 2. Draw non-bonded / long-range π pairs as dashed lines
            for (bond, _) in bondCounts where !skelSet.contains(bond) {
                guard let p1 = points[bond.i], let p2 = points[bond.j] else { continue }
                var path = Path()
                path.move(to: p1)
                path.addLine(to: p2)
                context.stroke(
                    path,
                    with: .color(accent.opacity(0.8)),
                    style: StrokeStyle(lineWidth: 1.8, dash: [4, 3])
                )
            }

            // 3. Draw lone pairs (•• or two fanned •• pairs) pointing away from neighbors
            for (lpIdx, count) in lpCounts {
                guard let center = points[lpIdx] else { continue }
                let nbrs = neighbors[lpIdx] ?? []
                var dx: CGFloat = 0
                var dy: CGFloat = -1
                if !nbrs.isEmpty {
                    var avgX: CGFloat = 0
                    var avgY: CGFloat = 0
                    for np in nbrs {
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
                let angles: [CGFloat] = count >= 2 ? [-0.90, 0.90] : [0.0]
                for ang in angles {
                    let c = cos(ang)
                    let sn = sin(ang)
                    let rdx = dx * c - dy * sn
                    let rdy = dx * sn + dy * c
                    let nx = -rdy
                    let ny = rdx
                    let dist: CGFloat = 13.5
                    let spread: CGFloat = 3.0
                    let d1 = CGPoint(x: center.x + rdx * dist + nx * spread, y: center.y + rdy * dist + ny * spread)
                    let d2 = CGPoint(x: center.x + rdx * dist - nx * spread, y: center.y + rdy * dist - ny * spread)
                    let r: CGFloat = 2.3
                    context.fill(Path(ellipseIn: CGRect(x: d1.x - r, y: d1.y - r, width: r * 2, height: r * 2)),
                                 with: .color(accent))
                    context.fill(Path(ellipseIn: CGRect(x: d2.x - r, y: d2.y - r, width: r * 2, height: r * 2)),
                                 with: .color(accent))
                }
            }

            // 3b. Draw unpaired radical electrons (•) in bright amber
            for (rIdx, rCount) in radCounts {
                guard let center = points[rIdx] else { continue }
                let nbrs = neighbors[rIdx] ?? []
                var dx: CGFloat = 0
                var dy: CGFloat = -1
                if !nbrs.isEmpty {
                    var avgX: CGFloat = 0
                    var avgY: CGFloat = 0
                    for np in nbrs {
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
                let hasLP = (lpCounts[rIdx] ?? 0) > 0
                let baseAngles: [CGFloat] = rCount >= 2 ? [-1.05, 1.05] : [hasLP ? 1.15 : 0.0]
                for ang in baseAngles {
                    let c = cos(ang)
                    let sn = sin(ang)
                    let rdx = dx * c - dy * sn
                    let rdy = dx * sn + dy * c
                    let dist: CGFloat = 13.5
                    let pt = CGPoint(x: center.x + rdx * dist, y: center.y + rdy * dist)
                    let r: CGFloat = 3.0
                    context.fill(Path(ellipseIn: CGRect(x: pt.x - r, y: pt.y - r, width: r * 2, height: r * 2)),
                                 with: .color(Color(red: 0.98, green: 0.62, blue: 0.12)))
                }
            }

            // 4. Draw atom labels and integer formal charge badges on top
            for (idx, pt) in points {
                guard let atom = atomByIdx[idx] else { continue }
                if !atom.inSubsystem && atom.symbol.uppercased() == "H" && atoms.count > 8 {
                    continue
                }
                drawAtomLabel(
                    context: &context,
                    symbol: atom.symbol,
                    at: pt,
                    inSubsystem: atom.inSubsystem,
                    darkMode: colorScheme == .dark,
                    fontSize: atom.inSubsystem ? 12 : 9.5
                )
                if let q = structure.formalCharges[idx], q != 0 {
                    let text: String
                    if q == 1 { text = "+" }
                    else if q == -1 { text = "−" }
                    else if q > 1 { text = "\(q)+" }
                    else { text = "\(-q)−" }
                    drawFormalChargeBadge(
                        context: &context,
                        text: text,
                        positive: q > 0,
                        at: CGPoint(x: pt.x + 10.5, y: pt.y - 9.5)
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

private func drawDoubleBond(
    context: inout GraphicsContext,
    p1: CGPoint,
    p2: CGPoint,
    baseWidth: CGFloat,
    accentWidth: CGFloat,
    offset: CGFloat,
    baseColor: Color,
    accentColor: Color,
    dashedAccent: Bool
) {
    let vx = p2.x - p1.x
    let vy = p2.y - p1.y
    let len = max(hypot(vx, vy), 1e-4)
    let nx = -vy / len * offset
    let ny = vx / len * offset

    var path1 = Path()
    path1.move(to: CGPoint(x: p1.x + nx, y: p1.y + ny))
    path1.addLine(to: CGPoint(x: p2.x + nx, y: p2.y + ny))
    context.stroke(path1, with: .color(baseColor), lineWidth: baseWidth)

    var path2 = Path()
    path2.move(to: CGPoint(x: p1.x - nx, y: p1.y - ny))
    path2.addLine(to: CGPoint(x: p2.x - nx, y: p2.y - ny))
    if dashedAccent {
        context.stroke(path2, with: .color(accentColor), style: StrokeStyle(lineWidth: accentWidth, dash: [4, 2.5]))
    } else {
        context.stroke(path2, with: .color(accentColor), lineWidth: accentWidth)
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
    context.stroke(centerPath, with: .color(baseColor), lineWidth: baseWidth)

    var topPath = Path()
    topPath.move(to: CGPoint(x: p1.x + nx, y: p1.y + ny))
    topPath.addLine(to: CGPoint(x: p2.x + nx, y: p2.y + ny))

    var botPath = Path()
    botPath.move(to: CGPoint(x: p1.x - nx, y: p1.y - ny))
    botPath.addLine(to: CGPoint(x: p2.x - nx, y: p2.y - ny))

    if dashedOuter {
        let style = StrokeStyle(lineWidth: accentWidth, dash: [4, 2.5])
        context.stroke(topPath, with: .color(accentColor), style: style)
        context.stroke(botPath, with: .color(accentColor), style: style)
    } else {
        context.stroke(topPath, with: .color(accentColor), lineWidth: accentWidth)
        context.stroke(botPath, with: .color(accentColor), lineWidth: accentWidth)
    }
}

private func drawAtomLabel(
    context: inout GraphicsContext,
    symbol: String,
    at pt: CGPoint,
    inSubsystem: Bool,
    darkMode: Bool,
    fontSize: CGFloat
) {
    let radius: CGFloat = inSubsystem ? (fontSize * 0.80) : (fontSize * 0.65)
    let bg: Color = darkMode ? Color(red: 0.14, green: 0.14, blue: 0.16) : Color.white
    let circle = Path(ellipseIn: CGRect(x: pt.x - radius, y: pt.y - radius, width: radius * 2, height: radius * 2))
    context.fill(circle, with: .color(bg.opacity(0.95)))

    let textColor: Color = inSubsystem ? ResonancePalette.elementColor(symbol) : Color.secondary.opacity(0.75)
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
