// SpectroscopyViews.swift
//
// First-principles IR and GIAO 1H/13C NMR spectrum visualizers.
// 1H NMR and 13C NMR follow Clayden's Organic Chemistry visual grammar:
// translucent colored circles behind atoms on the 2D skeletal structure
// paired with matching translucent vertical bands behind peaks on the spectrum,
// plus on-structure δ (ppm) annotations (and integration/multiplicity for 1H).
// Pure SwiftUI Canvas (iOS 15.5+ compatible).

import SwiftUI

// Clayden-inspired pastel-highlight + rich-ink color pairs.
private struct ClaydenTone {
    let highlight: Color
    let ink: Color
}

private let claydenPalette: [ClaydenTone] = [
    // 1. Rose / Pink (carbonyl C=O in Clayden heptan-2-one)
    ClaydenTone(
        highlight: Color(red: 0.93, green: 0.44, blue: 0.52),
        ink: Color(red: 0.80, green: 0.22, blue: 0.34)
    ),
    // 2. Peach / Warm Orange (alpha carbons)
    ClaydenTone(
        highlight: Color(red: 0.95, green: 0.62, blue: 0.33),
        ink: Color(red: 0.78, green: 0.40, blue: 0.08)
    ),
    // 3. Sage / Mint Green (terminal alkyl)
    ClaydenTone(
        highlight: Color(red: 0.38, green: 0.76, blue: 0.48),
        ink: Color(red: 0.16, green: 0.54, blue: 0.27)
    ),
    // 4. Warm Ochre / Tan (mid-chain alkyl)
    ClaydenTone(
        highlight: Color(red: 0.74, green: 0.60, blue: 0.42),
        ink: Color(red: 0.54, green: 0.40, blue: 0.22)
    ),
    // 5. Sky / Cerulean Blue
    ClaydenTone(
        highlight: Color(red: 0.32, green: 0.64, blue: 0.93),
        ink: Color(red: 0.11, green: 0.42, blue: 0.76)
    ),
    // 6. Soft Lavender / Plum
    ClaydenTone(
        highlight: Color(red: 0.64, green: 0.47, blue: 0.86),
        ink: Color(red: 0.45, green: 0.26, blue: 0.72)
    ),
    // 7. Teal / Seafoam
    ClaydenTone(
        highlight: Color(red: 0.26, green: 0.72, blue: 0.70),
        ink: Color(red: 0.10, green: 0.52, blue: 0.50)
    ),
    // 8. Coral / Terracotta
    ClaydenTone(
        highlight: Color(red: 0.89, green: 0.48, blue: 0.37),
        ink: Color(red: 0.72, green: 0.28, blue: 0.18)
    ),
]

private func claydenTone(for groupId: Int?) -> ClaydenTone {
    guard let gid = groupId, gid > 0 else {
        return ClaydenTone(highlight: .secondary, ink: .secondary)
    }
    return claydenPalette[(gid - 1) % claydenPalette.count]
}

private func isChineseLocale() -> Bool {
    let preferred = Locale.preferredLanguages.first ?? Locale.current.identifier
    return preferred.lowercased().hasPrefix("zh")
}

// MARK: - Unified Selectable Spectroscopy Panel (1H NMR | 13C NMR | IR)

enum SpectroscopyTab: String, CaseIterable, Identifiable {
    case hNMR = "1H"
    case cNMR = "13C"
    case ir = "IR"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .hNMR: return "¹H NMR"
        case .cNMR: return "¹³C NMR"
        case .ir: return "IR"
        }
    }
}

struct SpectroscopyPanel: View {
    @EnvironmentObject private var model: AppModel
    @State private var selectedTab: SpectroscopyTab = .hNMR

    var body: some View {
        Panel(title: L("results.spectroscopy"), systemImage: "waveform.path.ecg") {
            VStack(alignment: .leading, spacing: 14) {
                Picker(L("results.spectroscopy"), selection: $selectedTab) {
                    ForEach(SpectroscopyTab.allCases) { tab in
                        Text(tab.title).tag(tab)
                    }
                }
                .pickerStyle(.segmented)

                switch selectedTab {
                case .hNMR:
                    NMRTabContent(nucleus: "H")
                case .cNMR:
                    NMRTabContent(nucleus: "C")
                case .ir:
                    IRTabContent()
                }
            }
        }
    }
}

// MARK: - Dedicated 1H or 13C NMR Tab Content (Clayden Style)

private struct NMRTabContent: View {
    @EnvironmentObject private var model: AppModel
    let nucleus: String // "H" or "C"
    @State private var selectedGroupId: Int?
    @State private var showZoomSheet = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let nmr = model.nmrResult {
                let active = (nucleus == "H") ? nmr.proton : nmr.carbon

                if active.available {
                    // Integrated Clayden figure: 2D skeletal structure with colored circles + δ
                    // paired directly above the spectrum with matching colored vertical bands.
                    ZStack(alignment: .topTrailing) {
                        VStack(spacing: 0) {
                            ClaydenNMRStructureCanvas(
                                atoms: nmr.structureAtoms,
                                bonds: nmr.structureBonds,
                                targetElement: nucleus,
                                selectedGroupId: selectedGroupId
                            )
                            .frame(height: 205)

                            ClaydenNMRSpectrumCanvas(
                                nucleus: nucleus,
                                data: active,
                                selectedGroupId: selectedGroupId
                            )
                            .frame(height: 205)
                        }
                        .background(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .fill(Color(.secondarySystemGroupedBackground))
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .strokeBorder(Color.primary.opacity(0.08), lineWidth: 0.8)
                        )
                        .contentShape(Rectangle())
                        .onTapGesture { showZoomSheet = true }

                        Image(systemName: "arrow.up.left.and.arrow.down.right")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(.secondary)
                            .padding(6)
                            .background(.ultraThinMaterial, in: Circle())
                            .padding(8)
                    }

                    Text(L("results.nmr.claydenHint"))
                        .font(.caption2)
                        .foregroundStyle(.secondary)

                    nmrPeakTable(active)
                } else {
                    Text(nucleus == "H"
                         ? L("results.nmr.noProtons")
                         : L("results.nmr.noCarbons"))
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }

                HStack {
                    Text(String(
                        format: L("results.nmr.tmsFooter"),
                        nmr.tmsHShielding,
                        nmr.tmsCShielding
                    ))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
                    Spacer()
                    Button {
                        Task { await model.loadNMR() }
                    } label: {
                        Label(L("results.nmr.recompute"), systemImage: "arrow.clockwise")
                            .font(.caption)
                    }
                    .disabled(model.isLoadingNMR || model.isBusy)
                }
            } else {
                Text(L("results.nmr.prompt"))
                    .font(.callout)
                    .foregroundStyle(.secondary)

                if model.spin != 0 {
                    Text(L("results.nmr.openShellUnsupported"))
                        .font(.caption)
                        .foregroundStyle(.orange)
                } else if model.isLoadingNMR {
                    HStack(spacing: 8) {
                        ProgressView()
                        Text(L("results.nmr.computing"))
                            .font(.callout)
                            .foregroundStyle(.secondary)
                    }
                } else {
                    Button {
                        Task { await model.loadNMR() }
                    } label: {
                        Label(
                            nucleus == "H" ? L("results.nmr.compute1H") : L("results.nmr.compute13C"),
                            systemImage: "waveform"
                        )
                        .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(model.isBusy)
                }
            }
        }
        .onChange(of: nucleus) { _ in
            selectedGroupId = nil
        }
        .sheet(isPresented: $showZoomSheet) {
            if let nmr = model.nmrResult {
                ClaydenNMRZoomSheet(
                    nmr: nmr,
                    nucleus: nucleus,
                    selectedGroupId: selectedGroupId
                )
            }
        }
    }

    private func nmrPeakTable(_ data: NMRNucleusData) -> some View {
        let zh = isChineseLocale()
        return VStack(alignment: .leading, spacing: 6) {
            Text(L("results.nmr.tableTitle"))
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)

            HStack(spacing: 6) {
                Text(L("results.nmr.colSignal"))
                    .frame(width: 44, alignment: .leading)
                Text("δ (ppm)")
                    .frame(width: 60, alignment: .trailing)
                Text(nucleus == "H" ? L("results.nmr.colIntMult") : L("results.nmr.colCount"))
                    .frame(width: 64, alignment: .center)
                Text(L("results.nmr.colEnv"))
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .font(.caption2.weight(.semibold))
            .foregroundStyle(.secondary)

            Divider()

            ForEach(data.peaks) { peak in
                let isSelected = selectedGroupId == peak.groupId
                let tone = claydenTone(for: peak.groupId)
                Button {
                    selectedGroupId = isSelected ? nil : peak.groupId
                } label: {
                    HStack(spacing: 6) {
                        HStack(spacing: 5) {
                            Circle()
                                .fill(tone.highlight.opacity(0.65))
                                .overlay(Circle().stroke(tone.ink.opacity(0.8), lineWidth: 0.8))
                                .frame(width: 11, height: 11)
                            Text(peak.label)
                                .font(.caption.weight(.semibold).monospaced())
                        }
                        .frame(width: 44, alignment: .leading)

                        Text(String(format: nucleus == "H" ? "%.2f" : "%.1f", peak.deltaPpm))
                            .font(.caption.weight(.semibold).monospacedDigit())
                            .foregroundStyle(tone.ink)
                            .frame(width: 60, alignment: .trailing)

                        Text(nucleus == "H"
                             ? "\(peak.integration)H, \(peak.multiplicity)"
                             : "\(peak.integration)C")
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                            .frame(width: 64, alignment: .center)

                        Text(zh ? peak.environmentZh : peak.environmentEn)
                            .font(.caption)
                            .lineLimit(1)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .padding(.vertical, 4)
                    .padding(.horizontal, 4)
                    .background(
                        RoundedRectangle(cornerRadius: 6)
                            .fill(isSelected ? tone.highlight.opacity(0.22) : Color.clear)
                    )
                }
                .buttonStyle(.plain)
            }
        }
    }
}

// MARK: - Clayden 2D Skeletal Structure Canvas (Colored Circles Behind Vertices + δ Labels)

struct ClaydenNMRStructureCanvas: View {
    let atoms: [NMRStructureAtom]
    let bonds: [NMRStructureBond]
    let targetElement: String   // "H" or "C"
    let selectedGroupId: Int?

    var body: some View {
        Canvas { context, size in
            guard !atoms.isEmpty else { return }

            let isH = (targetElement == "H")
            let padX: CGFloat = isH ? 76 : 56
            let padY: CGFloat = 38
            let xs = atoms.map(\.x)
            let ys = atoms.map(\.y)
            let minX = xs.min() ?? -1
            let maxX = xs.max() ?? 1
            let minY = ys.min() ?? -1
            let maxY = ys.max() ?? 1
            let spanX = max(maxX - minX, 0.28)
            let spanY = max(maxY - minY, 0.28)
            let scale = min(
                max(20, size.width - 2 * padX) / spanX,
                max(20, size.height - 2 * padY) / spanY
            )
            let midX = (minX + maxX) * 0.5
            let midY = (minY + maxY) * 0.5

            var pts: [Int: CGPoint] = [:]
            var atomByIdx: [Int: NMRStructureAtom] = [:]
            var adjPts: [Int: [CGPoint]] = [:]
            var cx: CGFloat = 0
            var cy: CGFloat = 0

            for a in atoms {
                let p = CGPoint(
                    x: size.width * 0.5 + CGFloat(a.x - midX) * scale,
                    y: size.height * 0.5 - CGFloat(a.y - midY) * scale
                )
                pts[a.index] = p
                atomByIdx[a.index] = a
                cx += p.x
                cy += p.y
            }
            let centroid = CGPoint(x: cx / CGFloat(atoms.count), y: cy / CGFloat(atoms.count))

            for b in bonds {
                if let p1 = pts[b.a], let p2 = pts[b.b] {
                    adjPts[b.a, default: []].append(p2)
                    adjPts[b.b, default: []].append(p1)
                }
            }

            // 1. FIRST LAYER (underneath bonds, exact Clayden style!):
            //    Soft translucent colored circles behind each active C or H-bearing vertex!
            for a in atoms {
                guard let p = pts[a.index] else { continue }
                let activeGroupId: Int? = {
                    if isH {
                        return a.protonLabels.first?.groupId
                    } else if a.symbol == "C", a.deltaPpm != nil {
                        return a.groupId
                    }
                    return nil
                }()
                guard let gid = activeGroupId else { continue }
                let tone = claydenTone(for: gid)
                let isSelected = (selectedGroupId == gid)
                let isDimmed = (selectedGroupId != nil && !isSelected)
                let radius: CGFloat = isSelected ? 15.0 : 12.5
                let alpha: Double = isSelected ? 0.62 : (isDimmed ? 0.16 : 0.44)

                let circle = Path(ellipseIn: CGRect(
                    x: p.x - radius, y: p.y - radius, width: radius * 2, height: radius * 2
                ))
                context.fill(circle, with: .color(tone.highlight.opacity(alpha)))
                if isSelected {
                    context.stroke(circle, with: .color(tone.ink.opacity(0.85)), lineWidth: 1.4)
                }
            }

            // Detect collinear linear sp-carbons (e.g. allenes C=C=C, cumulenes) for ChemDraw-style "•" dots
            var nmrNeighbors: [Int: [Int]] = [:]
            for b in bonds {
                nmrNeighbors[b.a, default: []].append(b.b)
                nmrNeighbors[b.b, default: []].append(b.a)
            }
            var nmrCumuleneDots = Set<Int>()
            for a in atoms where a.displayLabel.isEmpty {
                guard let center = pts[a.index] else { continue }
                let nbrs = nmrNeighbors[a.index] ?? []
                guard nbrs.count == 2, let p1 = pts[nbrs[0]], let p2 = pts[nbrs[1]] else { continue }
                let v1x = p1.x - center.x, v1y = p1.y - center.y
                let v2x = p2.x - center.x, v2y = p2.y - center.y
                let l1 = hypot(v1x, v1y), l2 = hypot(v2x, v2y)
                if l1 > 1e-3 && l2 > 1e-3 && ((v1x * v2x + v1y * v2y) / (l1 * l2)) < -0.94 {
                    nmrCumuleneDots.insert(a.index)
                }
            }

            // 2. SECOND LAYER: Crisp dark skeletal bonds passing right through the colored circles
            let bondColor = Color.primary.opacity(0.90)
            for b in bonds {
                guard let p1 = pts[b.a], let p2 = pts[b.b] else { continue }
                let a1 = atomByIdx[b.a]
                let a2 = atomByIdx[b.b]
                let dx = p2.x - p1.x
                let dy = p2.y - p1.y
                let len = max(hypot(dx, dy), 1)
                let ux = dx / len
                let uy = dy / len
                let nx = -uy
                let ny = ux

                let trim1: CGFloat = (a1?.displayLabel.isEmpty == false) ? 12.5 : (nmrCumuleneDots.contains(b.a) ? 5.5 : 0)
                let trim2: CGFloat = (a2?.displayLabel.isEmpty == false) ? 12.5 : (nmrCumuleneDots.contains(b.b) ? 5.5 : 0)
                guard len > trim1 + trim2 + 2 else { continue }
                let s = CGPoint(x: p1.x + ux * trim1, y: p1.y + uy * trim1)
                let e = CGPoint(x: p2.x - ux * trim2, y: p2.y - uy * trim2)

                if b.order >= 3 {
                    for off in [-3.3, 0.0, 3.3] {
                        var path = Path()
                        path.move(to: CGPoint(x: s.x + nx * off, y: s.y + ny * off))
                        path.addLine(to: CGPoint(x: e.x + nx * off, y: e.y + ny * off))
                        context.stroke(path, with: .color(bondColor), style: StrokeStyle(lineWidth: 1.5, lineCap: .round))
                    }
                } else if b.order == 2 {
                    if b.aromatic {
                        // ChemDraw / Clayden Kekule ring double bond: full outer sigma bond +
                        // slightly shortened inner pi bond offset cleanly toward the ring interior
                        var outer = Path()
                        outer.move(to: s)
                        outer.addLine(to: e)
                        context.stroke(outer, with: .color(bondColor), style: StrokeStyle(lineWidth: 1.85, lineCap: .round))

                        let mid = CGPoint(x: (p1.x + p2.x) * 0.5, y: (p1.y + p2.y) * 0.5)
                        let toCenterX = centroid.x - mid.x
                        let toCenterY = centroid.y - mid.y
                        let side: CGFloat = (toCenterX * nx + toCenterY * ny >= 0) ? 1.0 : -1.0
                        let inset: CGFloat = 4.8 * side
                        let shorten = min(len * 0.17, 9.0)
                        let ps = CGPoint(x: s.x + ux * shorten + nx * inset, y: s.y + uy * shorten + ny * inset)
                        let pe = CGPoint(x: e.x - ux * shorten + nx * inset, y: e.y - uy * shorten + ny * inset)
                        var inner = Path()
                        inner.move(to: ps)
                        inner.addLine(to: pe)
                        context.stroke(inner, with: .color(bondColor), style: StrokeStyle(lineWidth: 1.65, lineCap: .round))
                    } else {
                        for off in [-2.6, 2.6] {
                            var path = Path()
                            path.move(to: CGPoint(x: s.x + nx * off, y: s.y + ny * off))
                            path.addLine(to: CGPoint(x: e.x + nx * off, y: e.y + ny * off))
                            context.stroke(path, with: .color(bondColor), style: StrokeStyle(lineWidth: 1.75, lineCap: .round))
                        }
                    }
                } else {
                    var path = Path()
                    path.move(to: s)
                    path.addLine(to: e)
                    context.stroke(path, with: .color(bondColor), style: StrokeStyle(lineWidth: 1.85, lineCap: .round))
                }
            }

            // 3. THIRD LAYER: Crisp heteroatom labels (O, OH, NH2, N, Cl, etc.) and cumulene "•" dots
            for a in atoms {
                guard let p = pts[a.index] else { continue }
                if !a.displayLabel.isEmpty {
                    let txt = Text(a.displayLabel)
                        .font(.system(size: 14, weight: .bold, design: .rounded))
                        .foregroundColor(.primary)
                    context.draw(txt, at: p, anchor: .center)
                } else if nmrCumuleneDots.contains(a.index) {
                    let dr: CGFloat = 3.1
                    context.fill(
                        Path(ellipseIn: CGRect(x: p.x - dr, y: p.y - dr, width: dr * 2, height: dr * 2)),
                        with: .color(Color.primary)
                    )
                }
            }

            // Helper: largest angular gap bisector between incident bonds (never overlaps a bond,
            // including degree-3 ipso carbons like C1-OH in phenol!).
            func outwardDir(for idx: Int, at p: CGPoint) -> CGPoint {
                let nbrs = adjPts[idx] ?? []
                if nbrs.isEmpty { return CGPoint(x: 0, y: 1) }
                if nbrs.count == 1 {
                    let vx = p.x - nbrs[0].x
                    let vy = p.y - nbrs[0].y
                    let vl = max(hypot(vx, vy), 1)
                    return CGPoint(x: vx / vl, y: vy / vl)
                }
                let angles = nbrs.map { atan2($0.y - p.y, $0.x - p.x) }.sorted()
                var bestAngle: CGFloat = 0
                var bestScore: CGFloat = -1e9
                let outX = p.x - centroid.x
                let outY = p.y - centroid.y
                let outLen = max(hypot(outX, outY), 1)
                let uxOut = outX / outLen
                let uyOut = outY / outLen

                for i in 0..<angles.count {
                    let a1 = angles[i]
                    let a2 = (i + 1 < angles.count) ? angles[i + 1] : (angles[0] + 2 * .pi)
                    let gap = a2 - a1
                    let mid = a1 + gap * 0.5
                    let dx = cos(mid)
                    let dy = sin(mid)
                    // Prefer the largest angular gap; break ties (e.g., 3x120 deg) by pointing
                    // outward from molecule centroid so labels sit outside rings!
                    let outwardBonus = (dx * uxOut + dy * uyOut) * 0.35
                    let score = gap + outwardBonus
                    if score > bestScore {
                        bestScore = score
                        bestAngle = mid
                    }
                }
                return CGPoint(x: cos(bestAngle), y: sin(bestAngle))
            }

            // 4. FOURTH LAYER: Matching-color δ values placed right beside each colored circle
            //    - 13C: "199.3" (clean δ value right beside the colored circle)
            //    - 1H:  "3.93 (2H, q)" (richer proton annotation right beside the colored circle)
            var placedRects: [CGRect] = []

            struct CircleLabel {
                let groupId: Int
                let primary: String
                let secondary: String
                let center: CGPoint
                let dir: CGPoint
            }

            var labels: [CircleLabel] = []
            for a in atoms {
                guard let p = pts[a.index] else { continue }
                let dir = outwardDir(for: a.index, at: p)
                if isH {
                    for (k, tag) in a.protonLabels.enumerated() {
                        let fan = CGFloat(k) * 0.65 - CGFloat(a.protonLabels.count - 1) * 0.325
                        let fx = dir.x * cos(fan) - dir.y * sin(fan)
                        let fy = dir.x * sin(fan) + dir.y * cos(fan)
                        labels.append(CircleLabel(
                            groupId: tag.groupId,
                            primary: String(format: "%.2f", tag.deltaPpm),
                            secondary: "(\(tag.integration)H, \(tag.multiplicity))",
                            center: p,
                            dir: CGPoint(x: fx, y: fy)
                        ))
                    }
                } else if a.symbol == "C", let delta = a.deltaPpm, let gid = a.groupId {
                    labels.append(CircleLabel(
                        groupId: gid,
                        primary: String(format: "%.1f", delta),
                        secondary: "",
                        center: p,
                        dir: dir
                    ))
                }
            }

            for lbl in labels {
                let tone = claydenTone(for: lbl.groupId)
                let isSelected = (selectedGroupId == lbl.groupId)
                let isDimmed = (selectedGroupId != nil && !isSelected)
                let ink = tone.ink.opacity(isDimmed ? 0.30 : 1.0)

                let estW: CGFloat = lbl.secondary.isEmpty
                    ? CGFloat(lbl.primary.count) * 6.5 + 4
                    : max(CGFloat(lbl.primary.count) * 6.5, CGFloat(lbl.secondary.count) * 5.2) + 8
                let estH: CGFloat = lbl.secondary.isEmpty ? 15 : 24

                // Sit right beside the colored circle (Clayden style!)
                let offsetDist: CGFloat = 15.5 + (abs(lbl.dir.x) * estW * 0.38) + (abs(lbl.dir.y) * estH * 0.38)
                var lx = min(max(lbl.center.x + lbl.dir.x * offsetDist, estW / 2 + 6), size.width - estW / 2 - 6)
                var ly = min(max(lbl.center.y + lbl.dir.y * offsetDist, estH / 2 + 6), size.height - estH / 2 - 6)

                var rect = CGRect(x: lx - estW / 2, y: ly - estH / 2, width: estW, height: estH)
                var tries = 0
                while placedRects.contains(where: { $0.intersects(rect.insetBy(dx: -2, dy: -2)) }) && tries < 8 {
                    let sign: CGFloat = (tries % 2 == 0) ? 1 : -1
                    let ang = sign * CGFloat((tries / 2) + 1) * 0.50
                    let rx = lbl.dir.x * cos(ang) - lbl.dir.y * sin(ang)
                    let ry = lbl.dir.x * sin(ang) + lbl.dir.y * cos(ang)
                    let d2 = offsetDist + CGFloat(tries / 2) * 5
                    lx = min(max(lbl.center.x + rx * d2, estW / 2 + 6), size.width - estW / 2 - 6)
                    ly = min(max(lbl.center.y + ry * d2, estH / 2 + 6), size.height - estH / 2 - 6)
                    rect = CGRect(x: lx - estW / 2, y: ly - estH / 2, width: estW, height: estH)
                    tries += 1
                }
                placedRects.append(rect)

                if lbl.secondary.isEmpty {
                    let txt = Text(lbl.primary)
                        .font(.system(size: isSelected ? 11.5 : 10.5, weight: .bold, design: .rounded))
                        .foregroundColor(ink)
                    context.draw(txt, at: CGPoint(x: rect.midX, y: rect.midY), anchor: .center)
                } else {
                    // Compact 2-line textbook readout right beside the circle:
                    // line 1: "3.93" (bold)
                    // line 2: "(2H, q)" (crisp smaller)
                    let line1 = Text(lbl.primary)
                        .font(.system(size: isSelected ? 11.5 : 10.5, weight: .bold, design: .rounded))
                        .foregroundColor(ink)
                    let line2 = Text(lbl.secondary)
                        .font(.system(size: 8.8, weight: .semibold, design: .rounded))
                        .foregroundColor(ink.opacity(0.88))
                    context.draw(line1, at: CGPoint(x: rect.midX, y: rect.midY - 5.2), anchor: .center)
                    context.draw(line2, at: CGPoint(x: rect.midX, y: rect.midY + 6.0), anchor: .center)
                }
            }
        }
    }
}

// MARK: - Clayden NMR Spectrum Canvas (Matching Translucent Vertical Color Bands + Dark Trace)

struct ClaydenNMRSpectrumCanvas: View {
    let nucleus: String     // "H" or "C"
    let data: NMRNucleusData
    let selectedGroupId: Int?

    var body: some View {
        Canvas { context, size in
            let leftPad: CGFloat = 14
            let rightPad: CGFloat = 14
            let topPad: CGFloat = 24
            let bottomPad: CGFloat = 34
            let plotRect = CGRect(
                x: leftPad,
                y: topPad,
                width: max(10, size.width - leftPad - rightPad),
                height: max(10, size.height - topPad - bottomPad)
            )

            let pMax = data.spectrum.ppmMax
            let pMin = data.spectrum.ppmMin
            func xPos(_ ppm: Double) -> CGFloat {
                let t = (pMax - ppm) / max(pMax - pMin, 0.1)
                return plotRect.minX + CGFloat(t) * plotRect.width
            }
            func yPos(_ intensity: Double) -> CGFloat {
                let clamped = min(1.05, max(0.0, intensity))
                return plotRect.maxY - CGFloat(clamped) * (plotRect.height * 0.88)
            }

            // 1. Clayden translucent vertical colored bands BEHIND each peak!
            var placedLabels: [CGRect] = []
            for peak in data.peaks {
                let tone = claydenTone(for: peak.groupId)
                let isSelected = (selectedGroupId == peak.groupId)
                let isDimmed = (selectedGroupId != nil && !isSelected)
                let px = xPos(peak.deltaPpm)
                let peakI = max(0.18, nearestIntensity(at: peak.deltaPpm))
                let topY = max(plotRect.minY, yPos(peakI) - 4)

                // Band width: wider for 1H multiplets, neat bar for 13C singlets
                let bandW: CGFloat = {
                    if nucleus == "H" {
                        return (peak.multiplicity == "s") ? 11 : 17
                    } else {
                        return 12
                    }
                }()
                let bandRect = CGRect(
                    x: px - bandW / 2,
                    y: topY,
                    width: bandW,
                    height: max(4, plotRect.maxY - topY)
                )
                let bandAlpha: Double = isSelected ? 0.58 : (isDimmed ? 0.14 : 0.40)
                context.fill(Path(bandRect), with: .color(tone.highlight.opacity(bandAlpha)))
                if isSelected {
                    context.stroke(Path(bandRect), with: .color(tone.ink.opacity(0.85)), lineWidth: 1.0)
                }

                // Peak δ label above the colored band
                let txtStr = nucleus == "H"
                    ? String(format: "%.2f", peak.deltaPpm)
                    : String(format: "%.1f", peak.deltaPpm)
                let estW = CGFloat(txtStr.count) * 5.8 + 6
                let estH: CGFloat = 13
                let bx = min(max(px, plotRect.minX + estW / 2 + 2), plotRect.maxX - estW / 2 - 2)
                var by = max(10, topY - 8)
                var rect = CGRect(x: bx - estW / 2, y: by - estH / 2, width: estW, height: estH)
                var tries = 0
                while placedLabels.contains(where: { $0.intersects(rect.insetBy(dx: -2, dy: -1)) }) && tries < 3 {
                    by = max(8, by - (estH + 1))
                    rect = CGRect(x: bx - estW / 2, y: by - estH / 2, width: estW, height: estH)
                    tries += 1
                }
                placedLabels.append(rect)

                let lbl = Text(txtStr)
                    .font(.system(size: 9.2, weight: .bold, design: .rounded))
                    .foregroundColor(tone.ink.opacity(isDimmed ? 0.30 : 1.0))
                context.draw(lbl, at: CGPoint(x: rect.midX, y: rect.midY), anchor: .center)
            }

            // 2. Crisp dark spectrum trace ON TOP of the translucent colored bands (exact Clayden look!)
            let count = min(data.spectrum.ppm.count, data.spectrum.intensity.count)
            if count >= 2 {
                var trace = Path()
                for i in 0..<count {
                    let pt = CGPoint(x: xPos(data.spectrum.ppm[i]), y: yPos(data.spectrum.intensity[i]))
                    if i == 0 { trace.move(to: pt) } else { trace.addLine(to: pt) }
                }
                context.stroke(trace, with: .color(Color.primary.opacity(0.90)), lineWidth: 1.25)
            }

            // 3. Clayden double-line ruler axis at bottom
            let barH: CGFloat = 5
            let rulerRect = CGRect(x: plotRect.minX, y: plotRect.maxY, width: plotRect.width, height: barH)
            context.stroke(Path(rulerRect), with: .color(.primary.opacity(0.55)), lineWidth: 0.9)

            let majorStep: Double = (nucleus == "H") ? 2.0 : 20.0
            let minorStep: Double = (nucleus == "H") ? 1.0 : 10.0
            var mt = floor(pMax / minorStep) * minorStep
            while mt >= pMin {
                let x = xPos(mt)
                let isMajor = abs(mt.truncatingRemainder(dividingBy: majorStep)) < 0.01
                var tick = Path()
                tick.move(to: CGPoint(x: x, y: plotRect.maxY + barH))
                tick.addLine(to: CGPoint(x: x, y: plotRect.maxY + barH + (isMajor ? 5.0 : 2.8)))
                context.stroke(tick, with: .color(.primary.opacity(0.55)), lineWidth: 0.85)

                if isMajor {
                    let lbl = Text("\(Int(mt))")
                        .font(.system(size: 9.5, design: .rounded))
                        .foregroundColor(.secondary)
                    context.draw(lbl, at: CGPoint(x: x, y: plotRect.maxY + barH + 6.5), anchor: .top)
                }
                mt -= minorStep
            }

            let axisTitle = Text("ppm")
                .font(.system(size: 9.5, weight: .semibold, design: .rounded))
                .foregroundColor(.secondary)
            context.draw(axisTitle, at: CGPoint(x: plotRect.midX, y: size.height - 2), anchor: .bottom)
        }
    }

    private func nearestIntensity(at delta: Double) -> Double {
        guard !data.spectrum.ppm.isEmpty else { return 0.5 }
        var best = 0.0
        for (i, p) in data.spectrum.ppm.enumerated() {
            if abs(p - delta) <= (nucleus == "H" ? 0.12 : 1.5) {
                best = max(best, data.spectrum.intensity[i])
            }
        }
        return best
    }
}

struct ClaydenNMRZoomSheet: View {
    let nmr: NMRResult
    let nucleus: String
    let selectedGroupId: Int?
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        let active = (nucleus == "H") ? nmr.proton : nmr.carbon
        return NavigationView {
            VStack(spacing: 8) {
                ClaydenNMRStructureCanvas(
                    atoms: nmr.structureAtoms,
                    bonds: nmr.structureBonds,
                    targetElement: nucleus,
                    selectedGroupId: selectedGroupId
                )
                .frame(maxWidth: .infinity, minHeight: 260, maxHeight: 340)

                ClaydenNMRSpectrumCanvas(
                    nucleus: nucleus,
                    data: active,
                    selectedGroupId: selectedGroupId
                )
                .frame(maxWidth: .infinity, minHeight: 240, maxHeight: 320)

                Spacer()
            }
            .padding()
            .navigationTitle(nucleus == "H" ? "¹H NMR" : "¹³C NMR")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button { dismiss() } label: {
                        Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary)
                    }
                }
            }
        }
    }
}

// MARK: - Dedicated IR Tab Content

private struct IRTabContent: View {
    @EnvironmentObject private var model: AppModel
    @State private var selectedModeIndex: Int?
    @State private var showAllModes = false
    @State private var showZoomSheet = false

    private var irQualityPickerRow: some View {
        HStack(spacing: 10) {
            Text(L("results.ir.qualityLabel"))
                .font(.caption)
                .foregroundStyle(.secondary)
            Picker(L("results.ir.qualityLabel"), selection: $model.irQuality) {
                Text(L("results.ir.qualityFast")).tag(IRQuality.fast)
                Text(L("results.ir.qualityPrecise")).tag(IRQuality.precise)
            }
            .pickerStyle(.segmented)
            .frame(maxWidth: 210)
            .disabled(model.isLoadingIR)
            Spacer()
        }
    }

    private var irProgressCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            let frac = model.irProgress?.fraction ?? 0.05
            HStack {
                Text(model.irProgress?.localizedDetail ?? L("results.ir.computing"))
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.primary)
                Spacer()
                Text(String(format: "%.0f%% · %.1fs", frac * 100.0, model.irElapsedSeconds))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            ProgressView(value: frac, total: 1.0)
                .progressViewStyle(.linear)
                .animation(.easeInOut(duration: 0.25), value: frac)
        }
        .padding(10)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(Color(.secondarySystemGroupedBackground))
        )
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            irQualityPickerRow

            if model.isLoadingIR {
                irProgressCard
            }

            if let ir = model.irResult {
                irSummaryRow(ir)

                ZStack(alignment: .topTrailing) {
                    IRSpectrumCanvas(
                        ir: ir,
                        selectedModeIndex: selectedModeIndex,
                        compact: false
                    )
                    .frame(height: 250)
                    .background(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .fill(Color(.secondarySystemGroupedBackground))
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .strokeBorder(Color.primary.opacity(0.08), lineWidth: 0.8)
                    )
                    .contentShape(Rectangle())
                    .onTapGesture { showZoomSheet = true }

                    Image(systemName: "arrow.up.left.and.arrow.down.right")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.secondary)
                        .padding(6)
                        .background(.ultraThinMaterial, in: Circle())
                        .padding(8)
                }

                Text(L("results.ir.singleBondNote"))
                    .font(.caption2)
                    .foregroundStyle(.secondary)

                irPeakTable(ir)

                HStack {
                    Text(ir.irQuality == "precise" ? L("results.ir.badgePrecise") : L("results.ir.badgeFast"))
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button {
                        Task { await model.loadIR() }
                    } label: {
                        Label(L("results.ir.recompute"), systemImage: "arrow.clockwise")
                            .font(.caption)
                    }
                    .disabled(model.isLoadingIR || model.isBusy)
                }
            } else if !model.isLoadingIR {
                Text(L("results.ir.prompt"))
                    .font(.callout)
                    .foregroundStyle(.secondary)

                Button {
                    Task { await model.loadIR() }
                } label: {
                    Label(L("results.ir.compute"), systemImage: "waveform.path.ecg")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(model.isBusy)
            }
        }
        .sheet(isPresented: $showZoomSheet) {
            if let ir = model.irResult {
                IRSpectrumZoomSheet(ir: ir, selectedModeIndex: selectedModeIndex)
            }
        }
    }

    private func irSummaryRow(_ ir: IRResult) -> some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(L("results.ir.modes"))
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                Text("\(ir.modes.count)")
                    .font(.subheadline.weight(.semibold).monospacedDigit())
            }
            Divider().frame(height: 24)
            VStack(alignment: .leading, spacing: 2) {
                Text("ZPE")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                Text(String(format: "%.5f Ha", ir.zpeHa))
                    .font(.subheadline.weight(.semibold).monospacedDigit())
            }
            if ir.imaginaryCount > 0 {
                Divider().frame(height: 24)
                Label(
                    String(format: L("results.ir.imaginary"), ir.imaginaryCount),
                    systemImage: "exclamationmark.triangle.fill"
                )
                .font(.caption.weight(.medium))
                .foregroundStyle(.orange)
            }
            Spacer()
        }
    }

    @ViewBuilder
    private func irPeakTable(_ ir: IRResult) -> some View {
        let sorted = ir.modes
            .filter { $0.frequencyCm1 > 0 }
            .sorted { $0.frequencyCm1 > $1.frequencyCm1 }
        let maxInt = max(sorted.map(\.intensityKmMol).max() ?? 1.0, 1.0)
        let visible = showAllModes ? sorted : Array(sorted.filter { $0.intensityKmMol >= 1.0 }.prefix(12))
        let rows = visible.isEmpty ? Array(sorted.prefix(10)) : visible

        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(L("results.ir.tableTitle"))
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                if sorted.count > rows.count || showAllModes {
                    Button(showAllModes ? L("results.ir.showStrong") : L("results.ir.showAll")) {
                        showAllModes.toggle()
                    }
                    .font(.caption)
                }
            }

            HStack(spacing: 8) {
                Text(L("results.ir.colFreq"))
                    .frame(width: 72, alignment: .trailing)
                Text(L("results.ir.colIntensity"))
                    .frame(width: 68, alignment: .trailing)
                Text(L("results.ir.colAssignment"))
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .font(.caption2.weight(.semibold))
            .foregroundStyle(.secondary)

            Divider()

            ForEach(rows) { mode in
                let isSelected = selectedModeIndex == mode.index
                let zh = isChineseLocale()
                Button {
                    selectedModeIndex = isSelected ? nil : mode.index
                } label: {
                    HStack(spacing: 8) {
                        Text(String(format: "%.1f", mode.frequencyCm1))
                            .font(.caption.monospacedDigit().weight(mode.annotateOnChart ? .semibold : .regular))
                            .frame(width: 72, alignment: .trailing)
                        HStack(spacing: 4) {
                            GeometryReader { g in
                                RoundedRectangle(cornerRadius: 2)
                                    .fill(mode.annotateOnChart ? Color.accentColor : Color.secondary.opacity(0.45))
                                    .frame(width: max(2, g.size.width * CGFloat(mode.intensityKmMol / maxInt)), height: 6)
                                    .frame(maxHeight: .infinity, alignment: .center)
                            }
                            .frame(width: 24, height: 12)
                            Text(String(format: "%.1f", mode.intensityKmMol))
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                                .frame(width: 40, alignment: .trailing)
                        }
                        .frame(width: 68, alignment: .trailing)
                        Text(zh ? mode.assignmentZh : mode.assignmentEn)
                            .font(.caption)
                            .foregroundStyle(mode.annotateOnChart ? .primary : .secondary)
                            .lineLimit(1)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .padding(.vertical, 4)
                    .padding(.horizontal, 4)
                    .background(
                        RoundedRectangle(cornerRadius: 6)
                            .fill(isSelected ? Color.accentColor.opacity(0.14) : Color.clear)
                    )
                }
                .buttonStyle(.plain)
            }
        }
    }
}

// MARK: - IR Spectrum Canvas (Reversed 4000 -> 400 cm^-1, downward %T)

struct IRSpectrumCanvas: View {
    let ir: IRResult
    let selectedModeIndex: Int?
    let compact: Bool

    var body: some View {
        Canvas { context, size in
            let leftPad: CGFloat = 40
            let rightPad: CGFloat = 14
            let topPad: CGFloat = 16
            let bottomPad: CGFloat = 34
            let plotRect = CGRect(
                x: leftPad,
                y: topPad,
                width: max(10, size.width - leftPad - rightPad),
                height: max(10, size.height - topPad - bottomPad)
            )

            let wMax = ir.wavenumberMax
            let wMin = ir.wavenumberMin
            func xPos(_ wn: Double) -> CGFloat {
                let t = (wMax - wn) / max(wMax - wMin, 1.0)
                return plotRect.minX + CGFloat(t) * plotRect.width
            }
            func yPos(_ pctT: Double) -> CGFloat {
                let clamped = min(105.0, max(0.0, pctT))
                let t = (105.0 - clamped) / 105.0
                return plotRect.minY + CGFloat(t) * plotRect.height
            }

            let yTicks: [Double] = [100, 75, 50, 25, 0]
            for yt in yTicks {
                let y = yPos(yt)
                var grid = Path()
                grid.move(to: CGPoint(x: plotRect.minX, y: y))
                grid.addLine(to: CGPoint(x: plotRect.maxX, y: y))
                context.stroke(grid, with: .color(.secondary.opacity(0.15)), lineWidth: 0.6)

                let lbl = Text("\(Int(yt))%")
                    .font(.system(size: 9, design: .monospaced))
                    .foregroundColor(.secondary)
                context.draw(lbl, at: CGPoint(x: leftPad - 6, y: y), anchor: .trailing)
            }

            let xTicks: [Double] = [4000, 3500, 3000, 2500, 2000, 1500, 1000, 500]
            for xt in xTicks {
                let x = xPos(xt)
                var grid = Path()
                grid.move(to: CGPoint(x: x, y: plotRect.minY))
                grid.addLine(to: CGPoint(x: x, y: plotRect.maxY))
                context.stroke(grid, with: .color(.secondary.opacity(0.12)), lineWidth: 0.6)

                let lbl = Text("\(Int(xt))")
                    .font(.system(size: 9, design: .monospaced))
                    .foregroundColor(.secondary)
                context.draw(lbl, at: CGPoint(x: x, y: plotRect.maxY + 6), anchor: .top)
            }

            let xTitle = Text("Wavenumber (cm⁻¹)")
                .font(.system(size: 9.5, weight: .medium))
                .foregroundColor(.secondary)
            context.draw(xTitle, at: CGPoint(x: plotRect.midX, y: size.height - 6), anchor: .bottom)

            context.stroke(Path(plotRect), with: .color(.secondary.opacity(0.35)), lineWidth: 0.9)

            let count = min(ir.wavenumbers.count, ir.transmittance.count)
            if count >= 2 {
                var trace = Path()
                var fill = Path()
                let baseY = yPos(100.0)
                fill.move(to: CGPoint(x: xPos(ir.wavenumbers[0]), y: baseY))
                for i in 0..<count {
                    let pt = CGPoint(x: xPos(ir.wavenumbers[i]), y: yPos(ir.transmittance[i]))
                    if i == 0 {
                        trace.move(to: pt)
                    } else {
                        trace.addLine(to: pt)
                    }
                    fill.addLine(to: pt)
                }
                fill.addLine(to: CGPoint(x: xPos(ir.wavenumbers[count - 1]), y: baseY))
                fill.closeSubpath()

                context.fill(fill, with: .color(Color.teal.opacity(0.12)))
                context.stroke(trace, with: .color(Color.teal), lineWidth: 1.5)
            }

            if let selIdx = selectedModeIndex,
               let mode = ir.modes.first(where: { $0.index == selIdx }),
               mode.frequencyCm1 >= wMin, mode.frequencyCm1 <= wMax {
                let sx = xPos(mode.frequencyCm1)
                var vline = Path()
                vline.move(to: CGPoint(x: sx, y: plotRect.minY))
                vline.addLine(to: CGPoint(x: sx, y: plotRect.maxY))
                context.stroke(vline, with: .color(.orange.opacity(0.75)), style: StrokeStyle(lineWidth: 1.2, dash: [4, 3]))
            }

            let annotated = ir.modes
                .filter { $0.annotateOnChart && $0.frequencyCm1 >= wMin && $0.frequencyCm1 <= wMax }
                .sorted { $0.frequencyCm1 > $1.frequencyCm1 }

            var placedBoxes: [CGRect] = []
            for mode in annotated {
                let px = xPos(mode.frequencyCm1)
                let tipT = nearestTransmittance(at: mode.frequencyCm1)
                let tipY = yPos(tipT)

                let labelText = mode.chartLabel
                let estW = CGFloat(labelText.count) * 6.4 + 12
                let estH: CGFloat = 18

                let bx = min(max(px, plotRect.minX + estW / 2 + 2), plotRect.maxX - estW / 2 - 2)
                var by = min(tipY + 18, plotRect.maxY - estH / 2 - 4)
                var rect = CGRect(x: bx - estW / 2, y: by - estH / 2, width: estW, height: estH)
                var tries = 0
                while placedBoxes.contains(where: { $0.intersects(rect.insetBy(dx: -3, dy: -2)) }) && tries < 4 {
                    by = max(plotRect.minY + estH / 2 + 4, by - (estH + 5))
                    rect = CGRect(x: bx - estW / 2, y: by - estH / 2, width: estW, height: estH)
                    tries += 1
                }
                placedBoxes.append(rect)

                var leader = Path()
                leader.move(to: CGPoint(x: px, y: tipY + 2))
                leader.addLine(to: CGPoint(x: rect.midX, y: rect.minY))
                context.stroke(leader, with: .color(.accentColor.opacity(0.7)), lineWidth: 0.9)

                let pill = Path(roundedRect: rect, cornerRadius: 5)
                context.fill(pill, with: .color(Color(.systemBackground).opacity(0.92)))
                context.stroke(pill, with: .color(.accentColor.opacity(0.7)), lineWidth: 0.9)

                let txt = Text(labelText)
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .foregroundColor(.accentColor)
                context.draw(txt, at: CGPoint(x: rect.midX, y: rect.midY), anchor: .center)
            }
        }
    }

    private func nearestTransmittance(at wn: Double) -> Double {
        guard !ir.wavenumbers.isEmpty else { return 50.0 }
        var bestIdx = 0
        var bestDist = Double.greatestFiniteMagnitude
        for (i, w) in ir.wavenumbers.enumerated() {
            let d = abs(w - wn)
            if d < bestDist {
                bestDist = d
                bestIdx = i
            }
        }
        return ir.transmittance[bestIdx]
    }
}

struct IRSpectrumZoomSheet: View {
    let ir: IRResult
    let selectedModeIndex: Int?
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationView {
            VStack(spacing: 12) {
                IRSpectrumCanvas(ir: ir, selectedModeIndex: selectedModeIndex, compact: false)
                    .frame(maxWidth: .infinity, minHeight: 360, maxHeight: 520)
                    .padding()
                Text(L("results.ir.singleBondNote"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .padding(.horizontal)
                Spacer()
            }
            .navigationTitle(L("results.ir"))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button { dismiss() } label: {
                        Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary)
                    }
                }
            }
        }
    }
}

// MARK: - Saved History Spectroscopy Panels (1H/13C NMR & IR)

/// Full interactive Clayden 1H / 13C NMR panel for a saved HistoryEntry.
struct NMRSavedPanel: View {
    let nmr: NMRResult
    @State private var nucleus: String = "H"
    @State private var selectedGroupId: Int?
    @State private var showZoomSheet = false

    var body: some View {
        Panel(title: L("results.nmr"), systemImage: "waveform") {
            VStack(alignment: .leading, spacing: 12) {
                Picker(L("results.nmr"), selection: $nucleus) {
                    Text("¹H NMR").tag("H")
                    Text("¹³C NMR").tag("C")
                }
                .pickerStyle(.segmented)

                let active = (nucleus == "H") ? nmr.proton : nmr.carbon
                if active.available {
                    ZStack(alignment: .topTrailing) {
                        VStack(spacing: 0) {
                            ClaydenNMRStructureCanvas(
                                atoms: nmr.structureAtoms,
                                bonds: nmr.structureBonds,
                                targetElement: nucleus,
                                selectedGroupId: selectedGroupId
                            )
                            .frame(height: 205)

                            ClaydenNMRSpectrumCanvas(
                                nucleus: nucleus,
                                data: active,
                                selectedGroupId: selectedGroupId
                            )
                            .frame(height: 205)
                        }
                        .background(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .fill(Color(.secondarySystemGroupedBackground))
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .strokeBorder(Color.primary.opacity(0.08), lineWidth: 0.8)
                        )
                        .contentShape(Rectangle())
                        .onTapGesture { showZoomSheet = true }

                        Image(systemName: "arrow.up.left.and.arrow.down.right")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(.secondary)
                            .padding(6)
                            .background(.ultraThinMaterial, in: Circle())
                            .padding(8)
                    }

                    Text(L("results.nmr.claydenHint"))
                        .font(.caption2)
                        .foregroundStyle(.secondary)

                    savedPeakTable(active)
                } else {
                    Text(nucleus == "H" ? L("results.nmr.noProtons") : L("results.nmr.noCarbons"))
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }

                Text(String(format: L("results.nmr.tmsFooter"), nmr.tmsHShielding, nmr.tmsCShielding))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        }
        .onAppear {
            if !nmr.proton.available && nmr.carbon.available {
                nucleus = "C"
            }
        }
        .onChange(of: nucleus) { _ in selectedGroupId = nil }
        .sheet(isPresented: $showZoomSheet) {
            ClaydenNMRZoomSheet(nmr: nmr, nucleus: nucleus, selectedGroupId: selectedGroupId)
        }
    }

    private func savedPeakTable(_ data: NMRNucleusData) -> some View {
        let zh = isChineseLocale()
        return VStack(alignment: .leading, spacing: 6) {
            Text(L("results.nmr.tableTitle"))
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)

            HStack(spacing: 6) {
                Text(L("results.nmr.colSignal")).frame(width: 52, alignment: .leading)
                Text("δ (ppm)").frame(width: 60, alignment: .trailing)
                Text(nucleus == "H" ? L("results.nmr.colIntMult") : L("results.nmr.colCount"))
                    .frame(width: 64, alignment: .trailing)
                Text(L("results.nmr.colEnv")).frame(maxWidth: .infinity, alignment: .leading)
            }
            .font(.caption2)
            .foregroundStyle(.secondary)
            Divider()

            ForEach(data.peaks) { peak in
                let tone = claydenTone(for: peak.groupId)
                let isSelected = (selectedGroupId == peak.groupId)
                Button {
                    selectedGroupId = isSelected ? nil : peak.groupId
                } label: {
                    HStack(spacing: 6) {
                        HStack(spacing: 4) {
                            Circle()
                                .fill(tone.highlight.opacity(0.65))
                                .overlay(Circle().stroke(tone.ink, lineWidth: 0.8))
                                .frame(width: 9, height: 9)
                            Text(peak.label)
                                .font(.caption.weight(.semibold).monospacedDigit())
                        }
                        .frame(width: 52, alignment: .leading)

                        Text(String(format: nucleus == "H" ? "%.2f" : "%.1f", peak.deltaPpm))
                            .font(.caption.weight(.semibold).monospacedDigit())
                            .foregroundStyle(tone.ink)
                            .frame(width: 60, alignment: .trailing)

                        Text(nucleus == "H"
                             ? "\(peak.integration)H, \(peak.multiplicity)"
                             : "\(peak.integration)C")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 64, alignment: .trailing)

                        Text(zh ? peak.environmentZh : peak.environmentEn)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .padding(.vertical, 3)
                    .padding(.horizontal, 4)
                    .background(
                        RoundedRectangle(cornerRadius: 6)
                            .fill(isSelected ? tone.highlight.opacity(0.18) : Color.clear)
                    )
                }
                .buttonStyle(.plain)
            }
        }
    }
}

/// Full interactive IR panel for a saved HistoryEntry.
struct IRSavedPanel: View {
    let ir: IRResult
    @State private var selectedModeIndex: Int?
    @State private var showAllModes = false
    @State private var showZoomSheet = false

    var body: some View {
        Panel(title: L("results.ir"), systemImage: "waveform.path.ecg") {
            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 12) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(L("results.ir.modes"))
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        Text("\(ir.modes.count)")
                            .font(.subheadline.weight(.semibold).monospacedDigit())
                    }
                    Divider().frame(height: 24)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("ZPE")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        Text(String(format: "%.5f Ha", ir.zpeHa))
                            .font(.subheadline.weight(.semibold).monospacedDigit())
                    }
                    if ir.imaginaryCount > 0 {
                        Divider().frame(height: 24)
                        Text(String(format: L("results.ir.imaginary"), ir.imaginaryCount))
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.orange)
                    }
                    Spacer()
                }

                ZStack(alignment: .topTrailing) {
                    IRSpectrumCanvas(
                        ir: ir,
                        selectedModeIndex: selectedModeIndex,
                        compact: false
                    )
                    .frame(height: 250)
                    .background(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .fill(Color(.secondarySystemGroupedBackground))
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .strokeBorder(Color.primary.opacity(0.08), lineWidth: 0.8)
                    )
                    .contentShape(Rectangle())
                    .onTapGesture { showZoomSheet = true }

                    Image(systemName: "arrow.up.left.and.arrow.down.right")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.secondary)
                        .padding(6)
                        .background(.ultraThinMaterial, in: Circle())
                        .padding(8)
                }

                Text(L("results.ir.singleBondNote"))
                    .font(.caption2)
                    .foregroundStyle(.secondary)

                savedModeTable

                Text(ir.irQuality == "precise" ? L("results.ir.badgePrecise") : L("results.ir.badgeFast"))
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
        .sheet(isPresented: $showZoomSheet) {
            IRSpectrumZoomSheet(ir: ir, selectedModeIndex: selectedModeIndex)
        }
    }

    private var savedModeTable: some View {
        let zh = isChineseLocale()
        let filtered = ir.modes.filter { showAllModes || $0.intensityKmMol >= 5.0 || $0.annotateOnChart }
        let displayed = filtered.isEmpty ? ir.modes : filtered
        return VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(L("results.ir.tableTitle"))
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                if ir.modes.count > displayed.count || showAllModes {
                    Button(showAllModes ? L("results.ir.showStrong") : L("results.ir.showAll")) {
                        showAllModes.toggle()
                    }
                    .font(.caption2)
                }
            }

            HStack(spacing: 6) {
                Text("#").frame(width: 24, alignment: .leading)
                Text(L("results.ir.colFreq")).frame(width: 68, alignment: .trailing)
                Text(L("results.ir.colIntensity")).frame(width: 62, alignment: .trailing)
                Text(L("results.ir.colAssignment")).frame(maxWidth: .infinity, alignment: .leading)
            }
            .font(.caption2)
            .foregroundStyle(.secondary)
            Divider()

            ForEach(displayed) { mode in
                let isSelected = (selectedModeIndex == mode.index)
                Button {
                    selectedModeIndex = isSelected ? nil : mode.index
                } label: {
                    HStack(spacing: 6) {
                        Text("\(mode.index)")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 24, alignment: .leading)
                        Text(String(format: "%.1f", mode.frequencyCm1))
                            .font(.caption.weight(.semibold).monospacedDigit())
                            .foregroundStyle(mode.frequencyCm1 < 0 ? .orange : .primary)
                            .frame(width: 68, alignment: .trailing)
                        Text(String(format: "%.1f", mode.intensityKmMol))
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 62, alignment: .trailing)
                        Text(zh ? mode.assignmentZh : mode.assignmentEn)
                            .font(.caption2)
                            .foregroundStyle(mode.annotateOnChart ? .primary : .secondary)
                            .lineLimit(1)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .padding(.vertical, 3)
                    .padding(.horizontal, 4)
                    .background(
                        RoundedRectangle(cornerRadius: 6)
                            .fill(isSelected ? Color.accentColor.opacity(0.14) : Color.clear)
                    )
                }
                .buttonStyle(.plain)
            }
        }
    }
}
