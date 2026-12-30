namespace TesseractLens

/-- A 4D hypercube vertex represented as four Boolean coordinates. -/
structure Vertex4D where
  x : Bool
  y : Bool
  z : Bool
  w : Bool
deriving DecidableEq, Repr

def hammingDist (a b : Vertex4D) : Nat :=
  (if a.x != b.x then 1 else 0) +
  (if a.y != b.y then 1 else 0) +
  (if a.z != b.z then 1 else 0) +
  (if a.w != b.w then 1 else 0)

def isEdge (a b : Vertex4D) : Bool :=
  hammingDist a b == 1

theorem isEdge_symm (a b : Vertex4D) : isEdge a b = isEdge b a := by
  cases a <;> cases b <;> decide +revert

/-- Integer coordinate clamping for deterministic bounds checking. -/
def clampCoord (minVal maxVal val : Int) : Int :=
  if val < minVal then minVal
  else if val > maxVal then maxVal
  else val

theorem clampCoord_in_bounds (minVal maxVal val : Int) (h : minVal ≤ maxVal) :
    minVal ≤ clampCoord minVal maxVal val ∧ clampCoord minVal maxVal val ≤ maxVal := by
  unfold clampCoord
  split
  · exact ⟨Int.le_refl _, h⟩
  · split
    · exact ⟨h, Int.le_refl _⟩
    · rename_i h1 h2
      omega

/-- All 16 vertices of the 4D hypercube. -/
def allVertices : List Vertex4D :=
  [ ⟨false, false, false, false⟩, ⟨false, false, false, true⟩,
    ⟨false, false, true, false⟩,  ⟨false, false, true, true⟩,
    ⟨false, true, false, false⟩,  ⟨false, true, false, true⟩,
    ⟨false, true, true, false⟩,   ⟨false, true, true, true⟩,
    ⟨true, false, false, false⟩,  ⟨true, false, false, true⟩,
    ⟨true, false, true, false⟩,   ⟨true, false, true, true⟩,
    ⟨true, true, false, false⟩,   ⟨true, true, false, true⟩,
    ⟨true, true, true, false⟩,    ⟨true, true, true, true⟩ ]

theorem allVertices_nodup : allVertices.Nodup := by
  decide

theorem tesseract_has_16_vertices : allVertices.length = 16 := by
  rfl

/-- All undirected edges (ordered pairs i < j with Hamming distance 1). -/
def undirectedEdges : List (Vertex4D × Vertex4D) :=
  (allVertices.zipIdx.flatMap fun (u, i) =>
    allVertices.zipIdx.filterMap fun (v, j) =>
      if i < j && isEdge u v then some (u, v) else none)

theorem tesseract_has_32_edges : undirectedEdges.length = 32 := by
  decide

#print axioms clampCoord_in_bounds
#print axioms tesseract_has_16_vertices
#print axioms tesseract_has_32_edges

end TesseractLens
