// MoleculeView.swift
//
// Renders the current geometry as a ball-and-stick model with SceneKit.
// Bond and atom colours come from the engine's CPK palette so the 3D view and
// the element table stay consistent.
//
// Sizing and camera framing come from ``MoleculeLayout``, which is plain
// Foundation and therefore covered by the host tests. Everything here is
// SceneKit plumbing: building the node graph, and updating it without throwing
// away the user's rotation.

import SwiftUI
import SceneKit

/// Ball-and-stick renderer for the current molecule.
///
/// When ``surface`` is set the orbital is drawn into the same scene as the
/// molecule, as a translucent envelope around each lobe.  Sharing the scene is
/// what puts the orbital at its correct position in the molecule: both are in
/// the same absolute frame, so there is no alignment to get wrong.
struct MoleculeView: UIViewRepresentable {
    let geometry: GeometryDescription?
    let elementTable: [Element]
    /// The orbital to overlay, or ``nil`` for the molecule alone.
    var surface: OrbitalSurface? = nil
    /// Whether the orbital envelope is drawn, so the molecule can be seen
    /// without it.
    var showsOrbital: Bool = true
    /// How opaque the envelope is drawn.  Applied to the existing material, so
    /// changing it never rebuilds the mesh.
    var orbitalOpacity: Double = MoleculeLayout.defaultOrbitalOpacity
    /// The electron-density cloud to overlay, or ``nil``.  Drawn as one closed
    /// translucent surface coloured by the density at each atom's position,
    /// around the same molecule and in the same frame as the orbital would be.
    var density: DensitySurface? = nil
    /// Whether the density cloud is drawn.
    var showsDensity: Bool = true
    var densityOpacity: Double = MoleculeLayout.defaultDensityOpacity

    func makeCoordinator() -> Coordinator {
        Coordinator()
    }

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView()
        view.allowsCameraControl = true
        // Pure black canvas matching the dark UI so bright translucent orbitals
        // and rainbow MEP surfaces stand out with high contrast.
        view.backgroundColor = .black
        // 2x MSAA + on-demand rendering (isPlaying = false, rendersContinuously = false)
        // keeps edges crisp while idling at 0% GPU so the device stays cool.
        view.antialiasingMode = .multisampling2X
        view.isPlaying = false
        view.rendersContinuously = false
        view.isJitteringEnabled = false
        view.preferredFramesPerSecond = 60
        view.autoenablesDefaultLighting = false
        view.scene = SCNScene()
        context.coordinator.installRig(in: view)
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {
        let changed = context.coordinator.update(
            geometry: geometry, elements: elementTable,
            surface: surface, showsOrbital: showsOrbital,
            orbitalOpacity: orbitalOpacity,
            density: density, showsDensity: showsDensity,
            densityOpacity: densityOpacity)
        if changed {
            SCNTransaction.flush()
            view.setNeedsDisplay()
        }
    }

    // MARK: - Node graph

    /// Owns the scene contents across SwiftUI updates.
    ///
    /// ``updateUIView`` runs on every keystroke in the atom editor, so the scene
    /// must be updated rather than replaced: assigning a new ``SCNScene``
    /// reset the camera each time, and the model jumped back to its start
    /// orientation while the user was turning it.
    final class Coordinator {
        private let content = SCNNode()
        private let cameraNode = SCNNode()
        /// The orbital envelope, kept separate from the molecule so hiding it
        /// does not disturb the molecule's nodes or the camera.
        private let orbitalNode = SCNNode()
        /// The density cloud, likewise kept separate: it is a different overlay
        /// on the same molecule, and the two can be shown independently.
        private let densityNode = SCNNode()
        private var atomNodes: [Int: SCNNode] = [:]
        private var bondNodes: [SCNNode] = []
        /// Identifies the geometry currently built, so identical input does not
        /// rebuild the graph.
        private var signature = ""
        /// Identifies the orbital currently built, so a rebuild only happens
        /// when the orbital itself changes and not on every SwiftUI update.
        private var orbitalSignature = ""
        /// Identifies the density cloud currently built, for the same reason.
        private var densitySignature = ""
        /// How far the current envelope reaches from the origin, so the camera
        /// can frame it.
        private var orbitalRadius: Double = 0
        /// How far the current density cloud reaches.
        private var densityRadius: Double = 0
        private var cameraDistance: Double = 0
        private var appliedOrbitalOpacity: Double = -1
        private var appliedDensityOpacity: Double = -1

        func installRig(in view: SCNView) {
            guard let scene = view.scene else { return }

            let camera = SCNCamera()
            camera.fieldOfView = CGFloat(MoleculeLayout.fieldOfViewDegrees)
            camera.zNear = 0.01
            camera.zFar = 500
            cameraNode.camera = camera
            cameraNode.name = "camera"
            scene.rootNode.addChildNode(cameraNode)
            view.pointOfView = cameraNode

            scene.rootNode.addChildNode(content)
            // Added after the molecule so its translucent envelope blends over
            // the atoms rather than being hidden behind them.  The density
            // cloud is added last so it wraps the orbital as well as the atoms
            // when both are shown.
            scene.rootNode.addChildNode(orbitalNode)
            scene.rootNode.addChildNode(densityNode)
            installLights(in: scene)
        }

        /// An icosahedral ring of equal lamps around the model, plus a
        /// surrounding light image, parented to the camera.
        ///
        /// Parented to the camera so the shading does not change when a larger
        /// molecule pushes the camera back.
        ///
        /// The rig has to be genuinely omnidirectional, and two earlier attempts
        /// were not.  Key/fill/rim at 700/320/260 all sat on the camera side, so
        /// the far side of the cloud fell into shadow and the dark end of the
        /// ramp came out black.  Six lamps on ±x, ±y and ±z are symmetric through
        /// the origin and their direction sum is exactly zero, which made them
        /// *look* omnidirectional — but a lamp on each axis leaves the diagonals
        /// lit by three lamps against the axis's one, so irradiance ran 1.00 on
        /// an axis to 1.73 at a corner.  ``MoleculeLayout.lamps`` now sits on the
        /// vertices of a regular icosahedron, which measures 1.17, and
        /// ``MoleculeLayout/irradianceSpread`` is the check.
        ///
        /// No ``ambient`` is set on the lamps: SceneKit sums ambient across
        /// lights, so a floor set here would be multiplied by twelve.  The floor
        /// is the light image's intensity instead, which is also what flattens
        /// the rig's residual directionality — see
        /// ``MoleculeLayout/environmentIntensity``.
        /// Lightweight WebMO-style studio lighting attached to the camera.
        ///
        /// Uses two camera-space directional lights (front-upper-left key +
        /// front-lower-right fill) and one ambient light with Blinn-Phong
        /// shading — zero IBL cube map and zero heavy PBR passes — so the front
        /// face always stays bright and silky-smooth as you rotate while keeping
        /// GPU power draw minimal.
        private func installLights(in scene: SCNScene) {
            let keyLight = SCNLight()
            keyLight.type = .directional
            keyLight.color = UIColor.white
            keyLight.intensity = 900
            let keyNode = SCNNode()
            keyNode.light = keyLight
            let keyInward = SCNVector3(0.40, -0.55, -0.73).normalized
            keyNode.orientation = Self.orientation(from: SCNVector3(0, 0, -1), to: keyInward)
            cameraNode.addChildNode(keyNode)

            let fillLight = SCNLight()
            fillLight.type = .directional
            fillLight.color = UIColor(red: 0.94, green: 0.97, blue: 1.0, alpha: 1)
            fillLight.intensity = 420
            let fillNode = SCNNode()
            fillNode.light = fillLight
            let fillInward = SCNVector3(-0.55, 0.40, -0.73).normalized
            fillNode.orientation = Self.orientation(from: SCNVector3(0, 0, -1), to: fillInward)
            cameraNode.addChildNode(fillNode)

            let ambientLight = SCNLight()
            ambientLight.type = .ambient
            ambientLight.color = UIColor.white
            ambientLight.intensity = 380
            let ambientNode = SCNNode()
            ambientNode.light = ambientLight
            scene.rootNode.addChildNode(ambientNode)
        }

        @discardableResult
        func update(geometry: GeometryDescription?, elements: [Element],
                    surface: OrbitalSurface? = nil, showsOrbital: Bool = true,
                    orbitalOpacity: Double = MoleculeLayout.defaultOrbitalOpacity,
                    density: DensitySurface? = nil, showsDensity: Bool = true,
                    densityOpacity: Double = MoleculeLayout.defaultDensityOpacity) -> Bool {
            var changed = false
            guard let geometry = geometry, !geometry.atoms.isEmpty else {
                if !content.isHidden || !orbitalNode.isHidden || !densityNode.isHidden {
                    changed = true
                }
                content.isHidden = true
                orbitalNode.isHidden = true
                densityNode.isHidden = true
                return changed
            }
            if content.isHidden { changed = true }
            content.isHidden = false

            var radii: [String: Double] = [:]
            for element in elements {
                radii[element.symbol] = element.covalentRadius
            }
            let layout = MoleculeLayout(geometry: geometry, covalentRadii: radii)

            let current = Self.signature(of: geometry)
            if signature != current {
                signature = current
                rebuild(layout: layout, elements: elements)
                changed = true
            }

            let prevOrbitalSig = orbitalSignature
            let prevDensitySig = densitySignature
            updateOrbital(showsOrbital ? surface : nil, centreOfMass: geometry.centreOfMass)
            updateDensity(showsDensity ? density : nil, centreOfMass: geometry.centreOfMass)
            if prevOrbitalSig != orbitalSignature || prevDensitySig != densitySignature {
                changed = true
            }
            if abs(orbitalOpacity - appliedOrbitalOpacity) > 1e-4 {
                appliedOrbitalOpacity = orbitalOpacity
                applyOpacity(orbitalOpacity, to: orbitalNode)
                changed = true
            }
            if abs(densityOpacity - appliedDensityOpacity) > 1e-4 {
                appliedDensityOpacity = densityOpacity
                applyOpacity(densityOpacity, to: densityNode,
                             floor: MoleculeLayout.minimumDensityOpacity)
                changed = true
            }
            // Either overlay can reach past the atoms, so both take part in the
            // framing; otherwise a diffuse cloud is cropped at the viewport.
            let overlay = max(orbitalNode.isHidden ? 0 : orbitalRadius,
                              densityNode.isHidden ? 0 : densityRadius)
            reframe(to: layout.cameraDistance, orbitalRadius: overlay)
            return changed
        }

        /// Sets an overlay's transparency on the materials already built.
        ///
        /// Separate from the mesh builders on purpose: opacity is a render
        /// property, and routing it through a rebuild would re-derive the
        /// geometry on every step of the slider drag.  The floor is applied here
        /// so a slider that reaches its bottom still leaves the surface visible
        /// as a shape rather than making it vanish.
        private func applyOpacity(_ opacity: Double, to node: SCNNode,
                                  floor: Double = MoleculeLayout.minimumOrbitalOpacity) {
            let clamped = min(max(opacity, floor), 1.0)
            SCNTransaction.begin()
            SCNTransaction.disableActions = true
            node.childNodes.forEach { child in
                child.geometry?.materials.forEach { material in
                    material.transparency = CGFloat(clamped)
                }
            }
            SCNTransaction.commit()
        }

        /// Builds the orbital nodes, or hides them when there is no surface.
        ///
        /// Rebuilt only when the orbital changes: the surface arrives as a
        /// fresh object on every load, so the signature is what stops a
        /// re-render on each SwiftUI update from discarding the mesh.
        private func updateOrbital(_ surface: OrbitalSurface?, centreOfMass: [Double]) {
            guard let surface = surface else {
                orbitalNode.isHidden = true
                orbitalNode.childNodes.forEach { $0.removeFromParentNode() }
                orbitalSignature = ""
                orbitalRadius = 0
                return
            }
            orbitalNode.isHidden = false

            let current = "\(surface.source)|\(surface.index)|\(surface.isovalueFraction)|"
                + "\(surface.triangleCount)|\(surface.pointsPerAxis)"
            if orbitalSignature != current {
                orbitalSignature = current
                orbitalNode.childNodes.forEach { $0.removeFromParentNode() }
                let meshes = OrbitalMeshPair(surface: surface, centreOfMass: centreOfMass)
                if let positive = meshes.positive {
                    orbitalNode.addChildNode(Self.makeOrbitalNode(positive, phase: .positive))
                }
                if let negative = meshes.negative {
                    orbitalNode.addChildNode(Self.makeOrbitalNode(negative, phase: .negative))
                }
                orbitalRadius = meshes.boundingRadius
                appliedOrbitalOpacity = -1
            }
        }

        /// Builds the density surface, or hides it when there is no cloud.
        ///
        /// Rebuilt only when the surface changes, for the same reason the
        /// orbital is: the surface arrives as a fresh object on every load, so
        /// the signature is what stops a re-render on each SwiftUI update from
        /// discarding the mesh.
        ///
        /// The mesh is drawn as a single closed surface with a colour per
        /// vertex, so there is no nesting and no render-order problem: the
        /// shell version drew nine translucent surfaces at one render order,
        /// and an outer one hid the inner ones from most angles.
        private func updateDensity(_ surface: DensitySurface?, centreOfMass: [Double]) {
            guard let surface = surface else {
                densityNode.isHidden = true
                densityNode.childNodes.forEach { $0.removeFromParentNode() }
                densitySignature = ""
                densityRadius = 0
                return
            }
            densityNode.isHidden = false

            let current = "\(surface.method)|\(surface.level)|\(surface.pointsPerAxis)|"
                + "\(surface.triangleCount)|\(surface.atoms.count)"
            if densitySignature != current {
                densitySignature = current
                densityNode.childNodes.forEach { $0.removeFromParentNode() }
                if let mesh = DensityMesh(surface: surface, centredOn: centreOfMass) {
                    densityNode.addChildNode(Self.makeColouredNode(
                        mesh,
                        opacity: MoleculeLayout.defaultDensityOpacity,
                        renderingOrder: 10))
                    densityRadius = mesh.boundingRadius
                    appliedDensityOpacity = -1
                } else {
                    densityRadius = 0
                }
            }
        }

        /// Which lobe a mesh is, which picks its colour.
        enum Phase { case positive, negative }

        /// An orbital lobe as a SceneKit node, shaded by the mesh's own normals.
        private static func makeOrbitalNode(_ mesh: OrbitalMesh, phase: Phase) -> SCNNode {
            // WebMO-style crimson red and royal blue lobes with glossy Blinn
            // shading so the ball-and-stick molecule remains clearly visible inside.
            let colour: UIColor = phase == .positive
                ? UIColor(red: 0.93, green: 0.25, blue: 0.25, alpha: 1)
                : UIColor(red: 0.22, green: 0.36, blue: 0.92, alpha: 1)
            return makeSurfaceNode(
                mesh, colour: colour,
                opacity: MoleculeLayout.defaultOrbitalOpacity, renderingOrder: 10)
        }

        /// A single-sided isosurface mesh as a SceneKit node.
        ///
        /// Shared by the orbital lobes and the density surface: both are
        /// translucent envelopes over the same molecule, and the only
        /// differences are the colour, the opening opacity and the render
        /// order that decides which blends over which.
        ///
        /// ``isDoubleSided`` is deliberately **false**.  It used to be true,
        /// which was right while the triangle winding was arbitrary: a
        /// double-sided surface shades and blends from either face, so the far
        /// wall of an envelope blended over the near wall and the surface read
        /// as a haze of mixed colours rather than as a shell.  The engine now
        /// orients every triangle outward, so culling back faces is correct and
        /// each surface contributes exactly one layer of colour.
        private static func makeSurfaceNode(
            _ mesh: OrbitalMesh, colour: UIColor, opacity: Double, renderingOrder: Int
        ) -> SCNNode {
            let source = SCNGeometrySource(
                data: Data(bytes: mesh.vertexData, count: mesh.vertexData.count * MemoryLayout<Float>.size),
                semantic: .vertex,
                vectorCount: mesh.vertexCount,
                usesFloatComponents: true,
                componentsPerVector: 3,
                bytesPerComponent: MemoryLayout<Float>.size,
                dataOffset: 0,
                dataStride: MemoryLayout<Float>.size * 6
            )
            let normalSource = SCNGeometrySource(
                data: Data(bytes: mesh.vertexData, count: mesh.vertexData.count * MemoryLayout<Float>.size),
                semantic: .normal,
                vectorCount: mesh.vertexCount,
                usesFloatComponents: true,
                componentsPerVector: 3,
                bytesPerComponent: MemoryLayout<Float>.size,
                dataOffset: MemoryLayout<Float>.size * 3,
                dataStride: MemoryLayout<Float>.size * 6
            )
            let element = SCNGeometryElement(
                data: Data(bytes: mesh.indices, count: mesh.indices.count * MemoryLayout<Int32>.size),
                primitiveType: .triangles,
                primitiveCount: mesh.triangleCount,
                bytesPerIndex: MemoryLayout<Int32>.size
            )
            let geometry = SCNGeometry(sources: [source, normalSource], elements: [element])

            let material = SCNMaterial()
            material.diffuse.contents = colour
            material.specular.contents = UIColor(white: 0.65, alpha: 1)
            material.shininess = 0.22
            material.transparency = CGFloat(opacity)
            material.transparencyMode = .aOne
            material.lightingModel = .blinn
            material.isDoubleSided = false
            material.writesToDepthBuffer = MoleculeLayout.orbitalWritesDepth
            material.blendMode = .alpha
            geometry.materials = [material]

            let node = SCNNode(geometry: geometry)
            node.renderingOrder = renderingOrder
            return node
        }

        /// The density surface as a node with a colour per vertex.
        ///
        /// Same geometry as ``makeSurfaceNode``, with a third source carrying
        /// the per-vertex colours, so the surface shows how dense the molecule is
        /// over each part of it.  The material's own ``diffuse`` is left white:
        /// with a ``.color`` source present the vertex colour is multiplied by
        /// it, and anything but white would tint every region the same way.
        ///
        /// ``writesToDepthBuffer`` is **false**, and that is the whole reason the
        /// opacity slider works.  It used to be true, on the theory that a
        /// closed surface should hide its own far wall.  What it actually did
        /// was hide the *molecule*: the cloud's near wall writes depth, so every
        /// atom behind it failed the depth test and was never drawn at all.  The
        /// screen showed the cloud composited over the background, with no
        /// molecule underneath — which is why the user saw the molecule as
        /// hidden *and* why dragging the transparency slider changed nothing,
        /// since there was nothing behind the cloud for it to reveal.  Apple's
        /// own guidance is the opposite of what the old code assumed:
        /// "Typically, you disable writing to the depth buffer when rendering
        /// semitransparent objects."
        ///
        /// The far wall stays out of the picture anyway, by back-face culling
        /// rather than by depth: the engine orients every triangle outward and
        /// ``isDoubleSided`` is false, so the far wall is discarded before it can
        /// blend.  That keeps the veil at exactly one layer while letting the
        /// atoms show through it — the same arrangement as the orbital lobes,
        /// which is why that slider always worked.
        ///
        /// Roughness is high because the material is physically based: with a
        /// smooth one the lamps concentrate into a small highlight that is
        /// hard on the eyes.
        private static let mepLutImage: UIImage = makeLutImage(useMEP: true)
        private static let densityLutImage: UIImage = makeLutImage(useMEP: false)

        private static func makeLutImage(useMEP: Bool) -> UIImage {
            let width = 256
            var pixels = [UInt8](repeating: 255, count: width * 4)
            for x in 0..<width {
                let u = Double(x) / Double(width - 1)
                let c = useMEP ? DensityPalette.mepColour(at: u) : DensityPalette.colour(at: u)
                let offset = x * 4
                pixels[offset] = UInt8(min(max(c.red * 255.0, 0), 255))
                pixels[offset + 1] = UInt8(min(max(c.green * 255.0, 0), 255))
                pixels[offset + 2] = UInt8(min(max(c.blue * 255.0, 0), 255))
                pixels[offset + 3] = 255
            }
            let colorSpace = CGColorSpaceCreateDeviceRGB()
            guard let provider = CGDataProvider(data: Data(pixels) as CFData),
                  let cgImage = CGImage(
                    width: width, height: 1,
                    bitsPerComponent: 8, bitsPerPixel: 32,
                    bytesPerRow: width * 4,
                    space: colorSpace,
                    bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                    provider: provider, decode: nil,
                    shouldInterpolate: true, intent: .defaultIntent
                  )
            else { return UIImage() }
            return UIImage(cgImage: cgImage)
        }

        private static func makeColouredNode(
            _ mesh: DensityMesh, opacity: Double, renderingOrder: Int
        ) -> SCNNode {
            let vertexSource = SCNGeometrySource(
                data: Data(bytes: mesh.vertexData, count: mesh.vertexData.count * MemoryLayout<Float>.size),
                semantic: .vertex,
                vectorCount: mesh.vertexCount,
                usesFloatComponents: true,
                componentsPerVector: 3,
                bytesPerComponent: MemoryLayout<Float>.size,
                dataOffset: 0,
                dataStride: MemoryLayout<Float>.size * 6
            )
            let normalSource = SCNGeometrySource(
                data: Data(bytes: mesh.vertexData, count: mesh.vertexData.count * MemoryLayout<Float>.size),
                semantic: .normal,
                vectorCount: mesh.vertexCount,
                usesFloatComponents: true,
                componentsPerVector: 3,
                bytesPerComponent: MemoryLayout<Float>.size,
                dataOffset: MemoryLayout<Float>.size * 3,
                dataStride: MemoryLayout<Float>.size * 6
            )
            let texcoordSource = SCNGeometrySource(
                data: Data(bytes: mesh.uvData, count: mesh.uvData.count * MemoryLayout<Float>.size),
                semantic: .texcoord,
                vectorCount: mesh.vertexCount,
                usesFloatComponents: true,
                componentsPerVector: 2,
                bytesPerComponent: MemoryLayout<Float>.size,
                dataOffset: 0,
                dataStride: MemoryLayout<Float>.size * 2
            )
            let element = SCNGeometryElement(
                data: Data(bytes: mesh.indices, count: mesh.indices.count * MemoryLayout<Int32>.size),
                primitiveType: .triangles,
                primitiveCount: mesh.triangleCount,
                bytesPerIndex: MemoryLayout<Int32>.size
            )
            let geometry = SCNGeometry(
                sources: [vertexSource, normalSource, texcoordSource], elements: [element])

            // Sample a 256x1 1D rainbow LUT texture via .texcoord instead of
            // using a .color vertex source: SceneKit Metal honours
            // material.transparency identically to the orbital lobes and also
            // interpolates the rainbow smoothly per pixel.
            let material = SCNMaterial()
            material.diffuse.contents = mesh.usesPotentialRamp ? Self.mepLutImage : Self.densityLutImage
            material.diffuse.wrapS = .clamp
            material.diffuse.wrapT = .clamp
            material.diffuse.minificationFilter = .linear
            material.diffuse.magnificationFilter = .linear
            material.specular.contents = UIColor(white: 0.45, alpha: 1)
            material.shininess = 0.20
            material.lightingModel = .blinn
            material.transparency = CGFloat(opacity)
            material.transparencyMode = .aOne
            material.isDoubleSided = false
            material.writesToDepthBuffer = MoleculeLayout.cloudWritesDepth
            material.blendMode = .alpha
            geometry.materials = [material]

            let node = SCNNode(geometry: geometry)
            node.renderingOrder = renderingOrder
            return node
        }

        /// Points the camera at the origin from its current direction.
        ///
        /// Only the distance changes, so an orbit the user has performed
        /// survives a geometry refresh.  The orbital radius is folded in so an
        /// envelope that reaches past the atoms is not cropped.
        private func reframe(to distance: Double, orbitalRadius: Double = 0) {
            let target = max(distance, MoleculeLayout.cameraDistance(forExtent: orbitalRadius))
            guard target > 0, target.isFinite else { return }
            let current = cameraNode.position
            let length = (current.x * current.x + current.y * current.y
                          + current.z * current.z).squareRoot()

            if length < 0.0001 {
                cameraNode.position = SCNVector3(0, 0, Float(target))
            } else if abs(target - cameraDistance) > 0.001 {
                let scale = Float(target / Double(length))
                cameraNode.position = SCNVector3(
                    current.x * scale, current.y * scale, current.z * scale)
            }
            cameraDistance = target
        }

        private func rebuild(layout: MoleculeLayout, elements: [Element]) {
            content.childNodes.forEach { $0.removeFromParentNode() }
            atomNodes.removeAll()
            bondNodes.removeAll()

            var colours: [String: Color] = [:]
            for element in elements where colours[element.symbol] == nil {
                colours[element.symbol] = element.color
            }

            // Bonds first so the spheres sit on top of the joins.
            for bond in layout.bonds {
                let node = Self.makeBond(
                    from: layout.atoms[bond.start], to: layout.atoms[bond.end],
                    radius: bond.radius)
                content.addChildNode(node)
                bondNodes.append(node)
            }

            for atom in layout.atoms {
                let node = Self.makeAtom(
                    atom, colour: colours[atom.element] ?? Color(UIColor.systemGray))
                content.addChildNode(node)
                atomNodes[atom.index] = node
            }
        }

        private static func signature(of geometry: GeometryDescription) -> String {
            var parts = [geometry.formula, String(geometry.atoms.count)]
            for atom in geometry.atoms {
                parts.append(atom.element)
                parts.append(atom.xyz.map { String(format: "%.4f", $0) }.joined(separator: ","))
            }
            return parts.joined(separator: "|")
        }

        // MARK: - Geometry construction

        private static func makeAtom(_ atom: MoleculeLayout.Atom, colour: Color) -> SCNNode {
            let sphere = SCNSphere(radius: CGFloat(atom.radius))
            sphere.segmentCount = 48

            let material = SCNMaterial()
            material.diffuse.contents = colour.uiColor
            material.specular.contents = UIColor(white: 0.75, alpha: 1)
            material.shininess = 0.35
            material.lightingModel = .blinn
            sphere.materials = [material]

            let node = SCNNode(geometry: sphere)
            node.position = SCNVector3(Float(atom.x), Float(atom.y), Float(atom.z))
            node.name = "atom-\(atom.index)"
            return node
        }

        private static func makeBond(
            from start: MoleculeLayout.Atom, to end: MoleculeLayout.Atom, radius: Double
        ) -> SCNNode {
            let a = SCNVector3(Float(start.x), Float(start.y), Float(start.z))
            let b = SCNVector3(Float(end.x), Float(end.y), Float(end.z))
            let delta = b - a
            let length = delta.length
            guard length > 0.0001 else { return SCNNode() }

            let cylinder = SCNCylinder(radius: CGFloat(radius), height: CGFloat(length))
            cylinder.radialSegmentCount = 24
            let material = SCNMaterial()
            material.diffuse.contents = UIColor(white: 0.72, alpha: 1)
            material.specular.contents = UIColor(white: 0.55, alpha: 1)
            material.shininess = 0.25
            material.lightingModel = .blinn
            cylinder.materials = [material]

            let node = SCNNode(geometry: cylinder)
            node.position = (a + b) / 2
            node.orientation = orientation(from: SCNVector3(0, 1, 0), to: delta.normalized)
            return node
        }

        /// Rotation that maps ``source`` onto ``target``.
        private static func orientation(from source: SCNVector3, to target: SCNVector3) -> SCNQuaternion {
            let dot = source.dot(target)
            if dot > 0.9999 { return SCNQuaternion(0, 0, 0, 1) }
            if dot < -0.9999 { return SCNQuaternion(1, 0, 0, 0) }
            let axis = source.cross(target)
            let quaternion = SCNQuaternion(axis.x, axis.y, axis.z, 1 + dot)
            return quaternion.normalized
        }
    }
}

// MARK: - Small vector helpers

private extension SCNVector3 {
    static func + (lhs: SCNVector3, rhs: SCNVector3) -> SCNVector3 {
        SCNVector3(lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z)
    }

    static func - (lhs: SCNVector3, rhs: SCNVector3) -> SCNVector3 {
        SCNVector3(lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z)
    }

    static func / (lhs: SCNVector3, rhs: Float) -> SCNVector3 {
        SCNVector3(lhs.x / rhs, lhs.y / rhs, lhs.z / rhs)
    }

    var length: Float { sqrt(x * x + y * y + z * z) }

    var normalized: SCNVector3 {
        let magnitude = length
        return magnitude > 0 ? self / magnitude : self
    }

    func dot(_ other: SCNVector3) -> Float { x * other.x + y * other.y + z * other.z }

    func cross(_ other: SCNVector3) -> SCNVector3 {
        SCNVector3(
            y * other.z - z * other.y,
            z * other.x - x * other.z,
            x * other.y - y * other.x
        )
    }
}

private extension SCNQuaternion {
    var normalized: SCNQuaternion {
        let magnitude = sqrt(x * x + y * y + z * z + w * w)
        guard magnitude > 0 else { return SCNQuaternion(0, 0, 0, 1) }
        return SCNQuaternion(x / magnitude, y / magnitude, z / magnitude, w / magnitude)
    }
}

private extension Color {
    var uiColor: UIColor { UIColor(self) }
}
