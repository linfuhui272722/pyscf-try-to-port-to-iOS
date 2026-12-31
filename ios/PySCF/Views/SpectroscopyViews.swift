// SpectroscopyViews.swift
//
// First-principles IR and GIAO 1H/13C NMR spectrum visualizers + 2D chemical
// structure shift annotator. Pure SwiftUI Canvas (iOS 15.5+ compatible).

import SwiftUI

// Shared scientific group palette for 1H / 13C NMR equivalence groups.
private let nmrGroupPalette: [Color] = [
    Color(red: 0.14, green: 0.49, blue: 0.96), // blue
    Color(red: 0.93, green: 0.42, blue: 0.15), // orange
    Color(red: 0.12, green: 0.67, blue: 0.45), // emerald
    Color(red: 0.62, green: 0.30, blue: 0.88), // purple
    Color(red: 0.89, green: 0.24, blue: 0.46), // rose
    Color(red: 0.08, green: 0.64, blue: 0.72), // teal
    Color(red: 0.80, green: 0.58, blue: 0.08), // amber
    Color(red: 0.40, green: 0.44, blue: 0.92), // indigo
]

private func nmrColor(for groupId: Int?) -> Color {
    guard let gid = groupId, gid > 0 else { return .secondary }
    return nmrGroupPalette[(gid - 1) % nmrGroupPalette.count]
}

private func isChineseLocale() -> Bool {
    let preferred = Locale.preferredLanguages.first ?? Locale.current.identifier
    return preferred.lowercased().hasPrefix("zh")
}

// MARK: - IR Spectroscopy Panel

struct IRPanel: View {
    @EnvironmentObject private var model: AppModel
    @State private var selectedModeIndex: Int?
    @State private var showAllModes = false
    @State private var showZoomSheet = false

    var body: some View {
        Panel(title: L("results.ir"), systemImage: "waveform.path.ecg") {
            VStack(alignment: .leading, spacing: 12) {
                if let ir = model.irResult {
                    irSummaryRow(ir)

                    // Realistic reversed-axis IR Transmittance spectrum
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

                    // Peak assignment table (sorted by wavenumber descending, like real IR)
                    irPeakTable(ir)

                    HStack {
                        Spacer()
                        Button {
                            Task { await model.loadIR() }
                        } label: {
                            Label(L("results.ir.recompute"), systemImage: "arrow.clockwise")
                                .font(.caption)
                        }
                        .disabled(model.isLoadingIR || model.isBusy)
                    }
                } else {
                    Text(L("results.ir.prompt"))
                        .font(.callout)
                        .foregroundStyle(.secondary)

                    if model.isLoadingIR {
                        HStack(spacing: 8) {
                            ProgressView()
                            Text(L("results.ir.computing"))
                                .font(.callout)
                                .foregroundStyle(.secondary)
                        }
                    } else {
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

            // Grid lines & axes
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

            // Axis title
            let xTitle = Text("Wavenumber (cm⁻¹)")
                .font(.system(size: 9.5, weight: .medium))
                .foregroundColor(.secondary)
            context.draw(xTitle, at: CGPoint(x: plotRect.midX, y: size.height - 6), anchor: .bottom)

            // Plot border
            context.stroke(Path(plotRect), with: .color(.secondary.opacity(0.35)), lineWidth: 0.9)

            // Draw Transmittance curve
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

            // Highlight selected mode if tapped in table
            if let selIdx = selectedModeIndex,
               let mode = ir.modes.first(where: { $0.index == selIdx }),
               mode.frequencyCm1 >= wMin, mode.frequencyCm1 <= wMax {
                let sx = xPos(mode.frequencyCm1)
                var vline = Path()
                vline.move(to: CGPoint(x: sx, y: plotRect.minY))
                vline.addLine(to: CGPoint(x: sx, y: plotRect.maxY))
                context.stroke(vline, with: .color(.orange.opacity(0.75)), style: StrokeStyle(lineWidth: 1.2, dash: [4, 3]))
            }

            // Annotate ONLY non-single-bond diagnostic peaks on the chart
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

                // Try placing badge just below the dip tip; stagger vertically if colliding
                var bx = min(max(px, plotRect.minX + estW / 2 + 2), plotRect.maxX - estW / 2 - 2)
                var by = min(tipY + 18, plotRect.maxY - estH / 2 - 4)
                var rect = CGRect(x: bx - estW / 2, y: by - estH / 2, width: estW, height: estH)
                var tries = 0
                while placedBoxes.contains(where: { $0.intersects(rect.insetBy(dx: -3, dy: -2)) }) && tries < 4 {
                    by = max(plotRect.minY + estH / 2 + 4, by - (estH + 5))
                    rect = CGRect(x: bx - estW / 2, y: by - estH / 2, width: estW, height: estH)
                    tries += 1
                }
                placedBoxes.append(rect)

                // Leader line from dip tip to badge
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

// MARK: - 1H & 13C NMR Panel

struct NMRPanel: View {
    @EnvironmentObject private var model: AppModel
    @State private var selectedNucleus: String = "H"
    @State private var selectedGroupId: Int?
    @State private var showStructureZoom = false

    var body: some View {
        Panel(title: L("results.nmr"), systemImage: "waveform") {
            VStack(alignment: .leading, spacing: 12) {
                if let nmr = model.nmrResult {
                    Picker(L("results.nmr.nucleus"), selection: $selectedNucleus) {
                        Text("¹H NMR").tag("H")
                        Text("¹³C NMR").tag("C")
                    }
                    .pickerStyle(.segmented)
                    .onChange(of: selectedNucleus) { _ in
                        selectedGroupId = nil
                    }

                    let active = (selectedNucleus == "H") ? nmr.proton : nmr.carbon

                    if active.available {
                        // 1. 2D Structure Formula with on-structure ppm annotations
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text(selectedNucleus == "H"
                                     ? L("results.nmr.structure1H")
                                     : L("results.nmr.structure13C"))
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(.secondary)
                                Spacer()
                                Text(L("results.nmr.tapToZoom"))
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }

                            ZStack(alignment: .topTrailing) {
                                NMRStructure2DCanvas(
                                    atoms: nmr.structureAtoms,
                                    bonds: nmr.structureBonds,
                                    targetElement: selectedNucleus,
                                    selectedGroupId: selectedGroupId
                                )
                                .frame(height: 230)
                                .background(
                                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                                        .fill(Color(.secondarySystemGroupedBackground))
                                )
                                .overlay(
                                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                                        .strokeBorder(Color.primary.opacity(0.08), lineWidth: 0.8)
                                )
                                .contentShape(Rectangle())
                                .onTapGesture { showStructureZoom = true }

                                Image(systemName: "arrow.up.left.and.arrow.down.right")
                                    .font(.caption2.weight(.semibold))
                                    .foregroundStyle(.secondary)
                                    .padding(6)
                                    .background(.ultraThinMaterial, in: Circle())
                                    .padding(8)
                            }
                        }

                        // 2. Realistic Reversed-Axis NMR Spectrum
                        NMRSpectrumCanvas(
                            nucleus: selectedNucleus,
                            data: active,
                            selectedGroupId: selectedGroupId
                        )
                        .frame(height: 220)
                        .background(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .fill(Color(.secondarySystemGroupedBackground))
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .strokeBorder(Color.primary.opacity(0.08), lineWidth: 0.8)
                        )

                        // 3. Peak assignment table
                        nmrPeakTable(active, nucleus: selectedNucleus)
                    } else {
                        Text(selectedNucleus == "H"
                             ? L("results.nmr.noProtons")
                             : L("results.nmr.noCarbons"))
                            .font(.callout)
                            .foregroundStyle(.secondary)
                    }

                    // TMS reference footer + recompute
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
                            Label(L("results.nmr.compute"), systemImage: "waveform")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(model.isBusy)
                    }
                }
            }
        }
        .sheet(isPresented: $showStructureZoom) {
            if let nmr = model.nmrResult {
                NMRStructureZoomSheet(
                    nmr: nmr,
                    targetElement: selectedNucleus,
                    selectedGroupId: selectedGroupId
                )
            }
        }
    }

    private func nmrPeakTable(_ data: NMRNucleusData, nucleus: String) -> some View {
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
                    .frame(width: 62, alignment: .center)
                Text(L("results.nmr.colEnv"))
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .font(.caption2.weight(.semibold))
            .foregroundStyle(.secondary)

            Divider()

            ForEach(data.peaks) { peak in
                let isSelected = selectedGroupId == peak.groupId
                let color = nmrColor(for: peak.groupId)
                Button {
                    selectedGroupId = isSelected ? nil : peak.groupId
                } label: {
                    HStack(spacing: 6) {
                        HStack(spacing: 4) {
                            Circle()
                                .fill(color)
                                .frame(width: 8, height: 8)
                            Text(peak.label)
                                .font(.caption.weight(.semibold).monospaced())
                        }
                        .frame(width: 44, alignment: .leading)

                        Text(String(format: nucleus == "H" ? "%.2f" : "%.1f", peak.deltaPpm))
                            .font(.caption.weight(.semibold).monospacedDigit())
                            .foregroundStyle(color)
                            .frame(width: 60, alignment: .trailing)

                        Text(nucleus == "H"
                             ? "\(peak.integration)H, \(peak.multiplicity)"
                             : "\(peak.integration)C")
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                            .frame(width: 62, alignment: .center)

                        Text(zh ? peak.environmentZh : peak.environmentEn)
                            .font(.caption)
                            .lineLimit(1)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .padding(.vertical, 4)
                    .padding(.horizontal, 4)
                    .background(
                        RoundedRectangle(cornerRadius: 6)
                            .fill(isSelected ? color.opacity(0.14) : Color.clear)
                    )
                }
                .buttonStyle(.plain)
            }
        }
    }
}

// MARK: - Clayden-Style 2D Skeletal Formula with Borderless Shift Annotations & Pointers

struct NMRStructure2DCanvas: View {
    let atoms: [NMRStructureAtom]
    let bonds: [NMRStructureBond]
    let targetElement: String   // "H" or "C"
    let selectedGroupId: Int?

    var body: some View {
        Canvas { context, size in
            guard !atoms.isEmpty else { return }

            // Generous margin for Clayden-style outward pointer arrows & shift text
            let padX: CGFloat = 76
            let padY: CGFloat = 48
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

            // Subtle Clayden textbook caption in top-left corner
            let isH = (targetElement == "H")
            let claydenAccent = isH
                ? Color(red: 0.11, green: 0.43, blue: 0.88)   // Clayden cobalt blue for 1H
                : Color(red: 0.82, green: 0.18, blue: 0.20)   // Clayden crimson red for 13C
            let legend = Text(isH ? "¹H NMR  δ (ppm)" : "¹³C NMR  δ (ppm)")
                .font(.system(size: 10, weight: .semibold, design: .rounded))
                .foregroundColor(claydenAccent.opacity(0.85))
            context.draw(legend, at: CGPoint(x: 12, y: 12), anchor: .topLeading)

            // 1. Draw crisp ChemDraw/Clayden skeletal bonds (zero trim at implicit carbon vertices!)
            let bondColor = Color.primary.opacity(0.85)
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

                let trim1: CGFloat = (a1?.displayLabel.isEmpty == false) ? 13 : 0
                let trim2: CGFloat = (a2?.displayLabel.isEmpty == false) ? 13 : 0
                guard len > trim1 + trim2 + 2 else { continue }
                let s = CGPoint(x: p1.x + ux * trim1, y: p1.y + uy * trim1)
                let e = CGPoint(x: p2.x - ux * trim2, y: p2.y - uy * trim2)

                if b.order >= 3 {
                    for off in [-3.4, 0.0, 3.4] {
                        var path = Path()
                        path.move(to: CGPoint(x: s.x + nx * off, y: s.y + ny * off))
                        path.addLine(to: CGPoint(x: e.x + nx * off, y: e.y + ny * off))
                        context.stroke(path, with: .color(bondColor), style: StrokeStyle(lineWidth: 1.5, lineCap: .round))
                    }
                } else if b.order == 2 {
                    for off in [-2.4, 2.4] {
                        var path = Path()
                        path.move(to: CGPoint(x: s.x + nx * off, y: s.y + ny * off))
                        path.addLine(to: CGPoint(x: e.x + nx * off, y: e.y + ny * off))
                        context.stroke(path, with: .color(bondColor), style: StrokeStyle(lineWidth: 1.75, lineCap: .round))
                    }
                } else {
                    var path = Path()
                    path.move(to: s)
                    path.addLine(to: e)
                    context.stroke(path, with: .color(bondColor), style: StrokeStyle(lineWidth: 1.85, lineCap: .round))
                }
            }

            // 2. Draw explicit heteroatom / terminal group labels (O, OH, NH2, N, Cl, etc.)
            for a in atoms {
                guard let p = pts[a.index], !a.displayLabel.isEmpty else { continue }
                let labelColor: Color = {
                    switch a.symbol {
                    case "O": return Color(red: 0.85, green: 0.18, blue: 0.18)
                    case "N": return Color(red: 0.16, green: 0.42, blue: 0.90)
                    case "S": return Color(red: 0.76, green: 0.58, blue: 0.04)
                    case "F", "Cl": return Color(red: 0.14, green: 0.65, blue: 0.32)
                    default: return Color.primary
                    }
                }()
                let txt = Text(a.displayLabel)
                    .font(.system(size: 14.5, weight: .semibold, design: .rounded))
                    .foregroundColor(labelColor)
                context.draw(txt, at: p, anchor: .center)
            }

            // Helper: compute clean exterior bisector unit vector pointing away from bonds
            func outwardVector(for idx: Int, at p: CGPoint) -> CGPoint {
                let nbrs = adjPts[idx] ?? []
                if nbrs.isEmpty {
                    return CGPoint(x: 0, y: -1)
                }
                var sumX: CGFloat = 0
                var sumY: CGFloat = 0
                for np in nbrs {
                    let vx = np.x - p.x
                    let vy = np.y - p.y
                    let vl = max(hypot(vx, vy), 1)
                    sumX += vx / vl
                    sumY += vy / vl
                }
                let sl = hypot(sumX, sumY)
                if sl > 0.15 {
                    // Point directly opposite the sum of incident bond vectors!
                    return CGPoint(x: -sumX / sl, y: -sumY / sl)
                }
                // Fallback: radially outward from molecule centroid
                let cxv = p.x - centroid.x
                let cyv = p.y - centroid.y
                let cl = hypot(cxv, cyv)
                return cl > 2 ? CGPoint(x: cxv / cl, y: cyv / cl) : CGPoint(x: 0, y: -1)
            }

            // Helper: draw thin Clayden straight pointer line with delicate filled arrowhead
            func drawClaydenArrow(from start: CGPoint, to tip: CGPoint, color: Color, lineWidth: CGFloat) {
                let dx = tip.x - start.x
                let dy = tip.y - start.y
                let len = hypot(dx, dy)
                guard len > 7 else { return }
                let ux = dx / len
                let uy = dy / len
                let nx = -uy
                let ny = ux

                var shaft = Path()
                shaft.move(to: start)
                shaft.addLine(to: CGPoint(x: tip.x - ux * 4.5, y: tip.y - uy * 4.5))
                context.stroke(shaft, with: .color(color), lineWidth: lineWidth)

                let headLen: CGFloat = 5.5
                let headHalfW: CGFloat = 2.5
                var head = Path()
                head.move(to: tip)
                head.addLine(to: CGPoint(x: tip.x - ux * headLen + nx * headHalfW, y: tip.y - uy * headLen + ny * headHalfW))
                head.addLine(to: CGPoint(x: tip.x - ux * headLen - nx * headHalfW, y: tip.y - uy * headLen - ny * headHalfW))
                head.closeSubpath()
                context.fill(head, with: .color(color))
            }

            // 3. Draw Clayden-style borderless shift labels + thin pointer arrows
            var placedRects: [CGRect] = []

            struct AnnotationItem {
                let atomIndex: Int
                let groupId: Int
                let primaryText: String
                let secondaryText: String
                let anchorPoint: CGPoint
                let dir: CGPoint
                let isImplicitVertex: Bool
            }

            var items: [AnnotationItem] = []
            for a in atoms {
                guard let p = pts[a.index] else { continue }
                let dir = outwardVector(for: a.index, at: p)
                if isH {
                    for (k, tag) in a.protonLabels.enumerated() {
                        // Slight angular fan if diastereotopic protons share one carbon
                        let fan = CGFloat(k) * 0.55 - CGFloat(a.protonLabels.count - 1) * 0.275
                        let fx = dir.x * cos(fan) - dir.y * sin(fan)
                        let fy = dir.x * sin(fan) + dir.y * cos(fan)
                        items.append(AnnotationItem(
                            atomIndex: a.index,
                            groupId: tag.groupId,
                            primaryText: String(format: "%.2f", tag.deltaPpm),
                            secondaryText: "(\(tag.integration)H, \(tag.multiplicity))",
                            anchorPoint: p,
                            dir: CGPoint(x: fx, y: fy),
                            isImplicitVertex: a.displayLabel.isEmpty
                        ))
                    }
                } else if a.symbol == "C", let delta = a.deltaPpm, let gid = a.groupId {
                    items.append(AnnotationItem(
                        atomIndex: a.index,
                        groupId: gid,
                        primaryText: String(format: "%.1f", delta),
                        secondaryText: "",
                        anchorPoint: p,
                        dir: dir,
                        isImplicitVertex: a.displayLabel.isEmpty
                    ))
                }
            }

            for item in items {
                let isHighlighted = (selectedGroupId == nil || selectedGroupId == item.groupId)
                let isSelected = (selectedGroupId == item.groupId)
                let groupColor = (selectedGroupId != nil)
                    ? nmrColor(for: item.groupId)
                    : nmrColor(for: item.groupId)
                let ink = groupColor.opacity(isHighlighted ? 1.0 : 0.30)

                // Highlight vertex dot when selected (or subtle dot on C vertex in 13C mode)
                if isSelected {
                    let halo = Path(ellipseIn: CGRect(
                        x: item.anchorPoint.x - 7, y: item.anchorPoint.y - 7, width: 14, height: 14
                    ))
                    context.fill(halo, with: .color(groupColor.opacity(0.24)))
                }
                if !isH && item.isImplicitVertex {
                    let dot = Path(ellipseIn: CGRect(
                        x: item.anchorPoint.x - 2.3, y: item.anchorPoint.y - 2.3, width: 4.6, height: 4.6
                    ))
                    context.fill(dot, with: .color(ink))
                }

                let fullText = item.secondaryText.isEmpty
                    ? item.primaryText
                    : "\(item.primaryText) \(item.secondaryText)"
                let estW = CGFloat(fullText.count) * 5.9 + 8
                let estH: CGFloat = 16

                // Place label cleanly outside the vertex along outward bisector
                let dist: CGFloat = isH ? 34 : 26
                let tipOffset: CGFloat = item.isImplicitVertex ? 5.5 : 13.5
                var lx = item.anchorPoint.x + item.dir.x * (dist + estW * 0.22)
                var ly = item.anchorPoint.y + item.dir.y * (dist + 4)
                lx = min(max(lx, estW / 2 + 6), size.width - estW / 2 - 6)
                ly = min(max(ly, estH / 2 + 22), size.height - estH / 2 - 6)

                var rect = CGRect(x: lx - estW / 2, y: ly - estH / 2, width: estW, height: estH)
                var tries = 0
                while placedRects.contains(where: { $0.intersects(rect.insetBy(dx: -3, dy: -2)) }) && tries < 8 {
                    let sign: CGFloat = (tries % 2 == 0) ? 1 : -1
                    let ang = sign * CGFloat((tries / 2) + 1) * 0.45
                    let rx = item.dir.x * cos(ang) - item.dir.y * sin(ang)
                    let ry = item.dir.x * sin(ang) + item.dir.y * cos(ang)
                    let extra = CGFloat(tries / 2) * 5
                    let nlx = min(max(item.anchorPoint.x + rx * (dist + extra + estW * 0.22), estW / 2 + 6), size.width - estW / 2 - 6)
                    let nly = min(max(item.anchorPoint.y + ry * (dist + extra + 4), estH / 2 + 22), size.height - estH / 2 - 6)
                    rect = CGRect(x: nlx - estW / 2, y: nly - estH / 2, width: estW, height: estH)
                    tries += 1
                }
                placedRects.append(rect)

                // Compute pointer arrow from edge of text rect toward the atom vertex
                let vx = item.anchorPoint.x - rect.midX
                let vy = item.anchorPoint.y - rect.midY
                let vlen = max(hypot(vx, vy), 1)
                let ux = vx / vlen
                let uy = vy / vlen

                // Start slightly outside the text bounding box
                let startOff = min(vlen * 0.45, abs(ux) * (estW * 0.52) + abs(uy) * (estH * 0.55))
                let arrowStart = CGPoint(x: rect.midX + ux * startOff, y: rect.midY + uy * startOff)
                let arrowTip = CGPoint(x: item.anchorPoint.x - ux * tipOffset, y: item.anchorPoint.y - uy * tipOffset)

                drawClaydenArrow(
                    from: arrowStart,
                    to: arrowTip,
                    color: ink.opacity(0.85),
                    lineWidth: isSelected ? 1.35 : 0.95
                )

                // Borderless Clayden textbook typography: bold shift + lighter (nH, mult)
                if item.secondaryText.isEmpty {
                    let t = Text(item.primaryText)
                        .font(.system(size: isSelected ? 12 : 11, weight: .bold, design: .rounded))
                        .foregroundColor(ink)
                    context.draw(t, at: CGPoint(x: rect.midX, y: rect.midY), anchor: .center)
                } else {
                    let combined = Text(item.primaryText)
                        .font(.system(size: isSelected ? 11.5 : 10.5, weight: .bold, design: .rounded))
                        .foregroundColor(ink)
                    + Text(" " + item.secondaryText)
                        .font(.system(size: 9.5, weight: .medium, design: .rounded))
                        .foregroundColor(ink.opacity(0.82))
                    context.draw(combined, at: CGPoint(x: rect.midX, y: rect.midY), anchor: .center)
                }
            }
        }
    }
}

struct NMRStructureZoomSheet: View {
    let nmr: NMRResult
    let targetElement: String
    let selectedGroupId: Int?
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationView {
            VStack(spacing: 12) {
                NMRStructure2DCanvas(
                    atoms: nmr.structureAtoms,
                    bonds: nmr.structureBonds,
                    targetElement: targetElement,
                    selectedGroupId: selectedGroupId
                )
                .frame(maxWidth: .infinity, minHeight: 380, maxHeight: 540)
                .padding()
                Spacer()
            }
            .navigationTitle(targetElement == "H"
                             ? L("results.nmr.structure1H")
                             : L("results.nmr.structure13C"))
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

// MARK: - Realistic Reversed-Axis NMR Spectrum Canvas

struct NMRSpectrumCanvas: View {
    let nucleus: String     // "H" or "C"
    let data: NMRNucleusData
    let selectedGroupId: Int?

    var body: some View {
        Canvas { context, size in
            let leftPad: CGFloat = 14
            let rightPad: CGFloat = 14
            let topPad: CGFloat = 28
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

            // Baseline & reversed ppm ticks
            let step: Double = (nucleus == "H") ? 2.0 : 20.0
            let firstTick = floor(pMax / step) * step
            var tick = firstTick
            while tick >= pMin {
                let x = xPos(tick)
                var grid = Path()
                grid.move(to: CGPoint(x: x, y: plotRect.minY))
                grid.addLine(to: CGPoint(x: x, y: plotRect.maxY))
                context.stroke(grid, with: .color(.secondary.opacity(0.13)), lineWidth: 0.6)

                let lbl = Text("\(Int(tick))")
                    .font(.system(size: 9, design: .monospaced))
                    .foregroundColor(.secondary)
                context.draw(lbl, at: CGPoint(x: x, y: plotRect.maxY + 6), anchor: .top)
                tick -= step
            }

            let axisLabel = Text(nucleus == "H" ? "¹H Chemical Shift δ (ppm)" : "¹³C Chemical Shift δ (ppm)")
                .font(.system(size: 9.5, weight: .medium))
                .foregroundColor(.secondary)
            context.draw(axisLabel, at: CGPoint(x: plotRect.midX, y: size.height - 6), anchor: .bottom)

            // Baseline
            var base = Path()
            base.move(to: CGPoint(x: plotRect.minX, y: plotRect.maxY))
            base.addLine(to: CGPoint(x: plotRect.maxX, y: plotRect.maxY))
            context.stroke(base, with: .color(.secondary.opacity(0.45)), lineWidth: 1.0)

            // Spectrum curve
            let count = min(data.spectrum.ppm.count, data.spectrum.intensity.count)
            let strokeColor: Color = (nucleus == "H") ? .indigo : .purple
            if count >= 2 {
                var trace = Path()
                for i in 0..<count {
                    let pt = CGPoint(x: xPos(data.spectrum.ppm[i]), y: yPos(data.spectrum.intensity[i]))
                    if i == 0 { trace.move(to: pt) } else { trace.addLine(to: pt) }
                }
                context.stroke(trace, with: .color(strokeColor), lineWidth: 1.35)
            }

            // Peak callout badges with collision avoidance
            var placed: [CGRect] = []
            for peak in data.peaks {
                let px = xPos(peak.deltaPpm)
                let color = nmrColor(for: peak.groupId)
                let isSelected = (selectedGroupId == peak.groupId)
                let tipY = yPos(nearestIntensity(at: peak.deltaPpm))

                if isSelected {
                    var hl = Path()
                    hl.move(to: CGPoint(x: px, y: plotRect.minY))
                    hl.addLine(to: CGPoint(x: px, y: plotRect.maxY))
                    context.stroke(hl, with: .color(color.opacity(0.55)), style: StrokeStyle(lineWidth: 1.2, dash: [3, 3]))
                }

                let textStr = nucleus == "H"
                    ? String(format: "%.2f (%dH,%@)", peak.deltaPpm, peak.integration, peak.multiplicity)
                    : String(format: "%.1f", peak.deltaPpm)
                let estW = CGFloat(textStr.count) * 5.6 + 10
                let estH: CGFloat = 16

                let bx = min(max(px, plotRect.minX + estW / 2 + 2), plotRect.maxX - estW / 2 - 2)
                var by = max(plotRect.minY - 8, tipY - 14)
                var rect = CGRect(x: bx - estW / 2, y: by - estH / 2, width: estW, height: estH)
                var tries = 0
                while placed.contains(where: { $0.intersects(rect.insetBy(dx: -2, dy: -2)) }) && tries < 4 {
                    by += (estH + 4)
                    rect = CGRect(x: bx - estW / 2, y: by - estH / 2, width: estW, height: estH)
                    tries += 1
                }
                placed.append(rect)

                var tickLine = Path()
                tickLine.move(to: CGPoint(x: px, y: tipY - 2))
                tickLine.addLine(to: CGPoint(x: rect.midX, y: rect.maxY))
                context.stroke(tickLine, with: .color(color.opacity(0.6)), lineWidth: 0.8)

                let pill = Path(roundedRect: rect, cornerRadius: 4.5)
                context.fill(pill, with: .color(Color(.systemBackground).opacity(0.92)))
                context.stroke(pill, with: .color(color.opacity(isSelected ? 1.0 : 0.75)), lineWidth: isSelected ? 1.3 : 0.85)

                let txt = Text(textStr)
                    .font(.system(size: 9, weight: .semibold, design: .monospaced))
                    .foregroundColor(color)
                context.draw(txt, at: CGPoint(x: rect.midX, y: rect.midY), anchor: .center)
            }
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
