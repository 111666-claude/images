package ops

import (
	"image"
	"image/color"
	"math/rand/v2"
	"testing"
)

// grayImage builds an origin-anchored RGBA whose R,G,B channels all hold the
// given gray values and whose alpha is fully opaque, so tests can reason about
// a single intensity plane.
func grayImage(w, h int, v []uint8) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for p := 0; p < w*h; p++ {
		i := p * 4
		img.Pix[i], img.Pix[i+1], img.Pix[i+2], img.Pix[i+3] = v[p], v[p], v[p], 255
	}
	return img
}

// grayOf reads back the R plane of an RGBA as a flat gray slice.
func grayOf(img *image.RGBA) []uint8 {
	w := img.Bounds().Dx()
	h := img.Bounds().Dy()
	out := make([]uint8, w*h)
	for p := range out {
		out[p] = img.Pix[p*4]
	}
	return out
}

// reconstructNaive is an independent reference for grayscale reconstruction by
// dilation: iterate the geodesic dilation
//
//	marker <- min(mask, max over connected neighbours of marker)
//
// until two successive frames are byte-identical. It is deliberately the
// textbook fixed point, with no raster-scan or queue machinery, so agreement
// with the production hybrid kernel is a real differential check rather than
// two implementations of the same trick.
func reconstructNaive(marker, mask []uint8, w, h int, eight bool) []uint8 {
	cur := append([]uint8(nil), marker...)
	for p := range cur {
		if cur[p] > mask[p] {
			cur[p] = mask[p]
		}
	}
	nbr := func(p int) []int {
		x, y := p%w, p/w
		var qs []int
		for dy := -1; dy <= 1; dy++ {
			for dx := -1; dx <= 1; dx++ {
				if dx == 0 && dy == 0 {
					continue
				}
				if !eight && dx != 0 && dy != 0 {
					continue
				}
				nx, ny := x+dx, y+dy
				if nx >= 0 && nx < w && ny >= 0 && ny < h {
					qs = append(qs, ny*w+nx)
				}
			}
		}
		return qs
	}
	for {
		next := append([]uint8(nil), cur...)
		changed := false
		for p := range cur {
			best := cur[p]
			for _, q := range nbr(p) {
				if cur[q] > best {
					best = cur[q]
				}
			}
			if best > mask[p] {
				best = mask[p]
			}
			if best != next[p] {
				next[p] = best
				changed = true
			}
		}
		cur = next
		if !changed {
			return cur
		}
	}
}

// TestReconstructHandCalc is the worked example from the requirement: a single
// bright seed on a two-pixel mask plateau must spread one step under
// four-connectivity and stop at the mask ceiling.
func TestReconstructHandCalc(t *testing.T) {
	marker := grayImage(3, 1, []uint8{0, 80, 0})
	mask := grayImage(3, 1, []uint8{0, 100, 100})
	out, err := Reconstruct(marker, mask, Connect4)
	if err != nil {
		t.Fatal(err)
	}
	want := []uint8{0, 80, 80}
	if got := grayOf(out); !equalBytes(got, want) {
		t.Fatalf("hand-calc reconstruction: got %v want %v", got, want)
	}
}

// TestReconstructLongCorridor is the editor's thin-channel case: a one-pixel
// winding corridor far longer than any fixed iteration budget. The seed must
// reach the far end of the corridor, and every off-corridor background pixel
// stays zero.
func TestReconstructLongCorridor(t *testing.T) {
	const w, h = 41, 41
	mask := make([]uint8, w*h) // all zero first
	// Carve a serpentine one-pixel corridor: alternating horizontal runs
	// joined at alternating ends.
	for row := 0; row < h; row++ {
		y := row
		if row%2 == 0 {
			for x := 0; x < w; x++ {
				mask[y*w+x] = 100
			}
		} else {
			x := w - 1
			mask[y*w+x] = 100
		}
		// Join this row to the next at the appropriate end.
		if row+1 < h {
			jx := 0
			if row%2 == 0 {
				jx = w - 1
			}
			mask[(row+1)*w+jx] = 100
		}
	}
	marker := make([]uint8, w*h)
	marker[0] = 80 // seed at the top-left mouth of the snake

	for _, conn := range []Connectivity{Connect4, Connect8} {
		out, err := Reconstruct(grayImage(w, h, marker), grayImage(w, h, mask), conn)
		if err != nil {
			t.Fatal(err)
		}
		got := grayOf(out)
		for p, m := range mask {
			switch {
			case m == 0 && got[p] != 0:
				t.Fatalf("conn %d: reconstruction leaked off the corridor at %d: %d", conn, p, got[p])
			case m != 0 && got[p] != 80:
				t.Fatalf("conn %d: corridor pixel %d not reached: got %d want 80", conn, p, got[p])
			}
		}
	}
}

// TestReconstructDisconnectedIsland stays zero: a bright mask region with no
// marker in its connected component cannot be reached, under either
// connectivity where the gap genuinely separates the components.
func TestReconstructDisconnectedIsland(t *testing.T) {
	const w, h = 5, 5
	mask := make([]uint8, w*h)
	marker := make([]uint8, w*h)
	// Mainland seeded at the left; an island 3x3 on the right separated by a
	// full one-pixel zero column (column 2).
	for y := 0; y < h; y++ {
		mask[y*w+0] = 100
		for x := 3; x < w; x++ {
			mask[y*w+x] = 100
		}
	}
	marker[2*w+0] = 90 // seed inside the mainland
	out, err := Reconstruct(grayImage(w, h, marker), grayImage(w, h, mask), Connect4)
	if err != nil {
		t.Fatal(err)
	}
	got := grayOf(out)
	for y := 0; y < h; y++ {
		for x := 3; x < w; x++ {
			if got[y*w+x] != 0 {
				t.Fatalf("island pixel (%d,%d) became %d; disconnected mask must stay at the zero marker", x, y, got[y*w+x])
			}
		}
		if got[y*w+0] != 90 {
			t.Fatalf("mainland pixel (%d,0) = %d want 90", y, got[y*w+0])
		}
	}

	// Eight-connectivity must not jump a full empty column either: diagonal
	// contact needs the corner to be present.
	out8, err := Reconstruct(grayImage(w, h, marker), grayImage(w, h, mask), Connect8)
	if err != nil {
		t.Fatal(err)
	}
	for y := 0; y < h; y++ {
		for x := 3; x < w; x++ {
			if v := out8.Pix[(y*w+x)*4]; v != 0 {
				t.Fatalf("Connect8 leaked across a full gap at (%d,%d): %d", x, y, v)
			}
		}
	}
}

// TestReconnectThroughDiagonal is the case that distinguishes the two
// adjacencies: two mask pixels touching only at a corner. Four-connectivity
// keeps the far pixel at its zero marker; eight-connectivity fills it.
func TestReconnectThroughDiagonal(t *testing.T) {
	const w, h = 2, 2
	mask := []uint8{100, 0, 0, 100} // diagonal pair only
	marker := []uint8{70, 0, 0, 0}

	out4, err := Reconstruct(grayImage(w, h, marker), grayImage(w, h, mask), Connect4)
	if err != nil {
		t.Fatal(err)
	}
	if v := out4.Pix[(1*w+1)*4]; v != 0 {
		t.Fatalf("Connect4 crossed a diagonal: far pixel = %d want 0", v)
	}
	out8, err := Reconstruct(grayImage(w, h, marker), grayImage(w, h, mask), Connect8)
	if err != nil {
		t.Fatal(err)
	}
	if v := out8.Pix[(1*w+1)*4]; v != 70 {
		t.Fatalf("Connect8 did not cross the diagonal: far pixel = %d want 70", v)
	}
}

// TestReconstructMatchesNaive fuzzes random marker/mask pairs and checks the
// hybrid kernel against the textbook fixed-point iteration for both
// connectivities, including markers deliberately placed above the mask.
func TestReconstructMatchesNaive(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x9e3779b97f4a7c15, 0x123456789abcdef0))
	for iter := 0; iter < 60; iter++ {
		w := 1 + rng.IntN(14)
		h := 1 + rng.IntN(14)
		n := w * h
		mask := make([]uint8, n)
		marker := make([]uint8, n)
		for p := range mask {
			mask[p] = uint8(rng.IntN(256))
			// Sometimes above the mask, sometimes zero, sometimes inside.
			marker[p] = uint8(rng.IntN(256))
		}
		// Guarantee at least one proper seed so the case is non-trivial.
		marker[0] = mask[0]
		for _, eight := range []bool{false, true} {
			conn := Connect4
			if eight {
				conn = Connect8
			}
			out, err := Reconstruct(grayImage(w, h, marker), grayImage(w, h, mask), conn)
			if err != nil {
				t.Fatal(err)
			}
			want := reconstructNaive(marker, mask, w, h, eight)
			got := grayOf(out)
			for p := range want {
				if got[p] != want[p] {
					t.Fatalf("iter %d conn %d %dx%d pixel %d: got %d want %d (mask %d marker %d)",
						iter, conn, w, h, p, got[p], want[p], mask[p], marker[p])
				}
				// Invariant: the fixed point always lies between the clipped
				// marker and the mask.
				lo := marker[p]
				if lo > mask[p] {
					lo = mask[p]
				}
				if got[p] < lo || got[p] > mask[p] {
					t.Fatalf("iter %d pixel %d outside [marker,mask]: %d not in [%d,%d]",
						iter, p, got[p], lo, mask[p])
				}
			}
		}
	}
}

// TestReconstructMaskCeiling proves propagation is capped per pixel by the
// mask rather than blindly copying the seed value: a seed of 200 meets a mask
// that steps down, so the output follows the mask downward.
func TestReconstructMaskCeiling(t *testing.T) {
	marker := grayImage(5, 1, []uint8{200, 0, 0, 0, 0})
	mask := grayImage(5, 1, []uint8{200, 150, 100, 50, 0})
	out, err := Reconstruct(marker, mask, Connect4)
	if err != nil {
		t.Fatal(err)
	}
	want := []uint8{200, 150, 100, 50, 0}
	if got := grayOf(out); !equalBytes(got, want) {
		t.Fatalf("mask ceiling not honoured: got %v want %v", got, want)
	}
}

// TestReconstructMarkerAboveMaskIsClipped covers the explicit contract for an
// over-bright marker: it is truncated to the mask instead of erroring, and the
// clipped value still propagates.
func TestReconstructMarkerAboveMaskIsClipped(t *testing.T) {
	marker := grayImage(3, 1, []uint8{250, 250, 0})
	mask := grayImage(3, 1, []uint8{100, 100, 100})
	out, err := Reconstruct(marker, mask, Connect4)
	if err != nil {
		t.Fatalf("marker above mask should clip, not error: %v", err)
	}
	want := []uint8{100, 100, 100}
	if got := grayOf(out); !equalBytes(got, want) {
		t.Fatalf("clipped reconstruction: got %v want %v", got, want)
	}
}

// TestReconstructPerChannel verifies the R, G, B planes are independent
// reconstructions and alpha comes from the mask.
func TestReconstructPerChannel(t *testing.T) {
	marker := image.NewRGBA(image.Rect(0, 0, 2, 1))
	mask := image.NewRGBA(image.Rect(0, 0, 2, 1))
	marker.SetRGBA(0, 0, color.RGBA{10, 20, 30, 255})
	marker.SetRGBA(1, 0, color.RGBA{0, 0, 0, 255})
	mask.SetRGBA(0, 0, color.RGBA{100, 100, 100, 128})
	mask.SetRGBA(1, 0, color.RGBA{100, 100, 100, 64})
	out, err := Reconstruct(marker, mask, Connect4)
	if err != nil {
		t.Fatal(err)
	}
	want := []color.RGBA{
		{10, 20, 30, 128},
		{10, 20, 30, 64},
	}
	for x, w := range want {
		if got := px(out, x, 0); got != w {
			t.Fatalf("pixel %d: got %v want %v", x, got, w)
		}
	}
}

// TestReconstructTransparentMask documents the transparent-pixel rule: alpha
// does not gate propagation, RGB still spreads, and mask alpha passes through.
func TestReconstructTransparentMask(t *testing.T) {
	marker := image.NewRGBA(image.Rect(0, 0, 2, 1))
	mask := image.NewRGBA(image.Rect(0, 0, 2, 1))
	marker.SetRGBA(0, 0, color.RGBA{90, 90, 90, 255})
	marker.SetRGBA(1, 0, color.RGBA{0, 0, 0, 0})
	mask.SetRGBA(0, 0, color.RGBA{100, 100, 100, 0})
	mask.SetRGBA(1, 0, color.RGBA{100, 100, 100, 0})
	out, err := Reconstruct(marker, mask, Connect4)
	if err != nil {
		t.Fatal(err)
	}
	if got := px(out, 1, 0); got != (color.RGBA{90, 90, 90, 0}) {
		t.Fatalf("transparent mask pixel: got %v want {90 90 90 0}", got)
	}
}

func TestReconstructErrors(t *testing.T) {
	mk := grayImage(3, 2, make([]uint8, 6))
	ms := grayImage(3, 2, make([]uint8, 6))

	t.Run("bad connectivity", func(t *testing.T) {
		if _, err := Reconstruct(mk, ms, Connectivity(0)); err == nil {
			t.Fatal("expected error for connectivity 0")
		}
		if _, err := Reconstruct(mk, ms, Connectivity(7)); err == nil {
			t.Fatal("expected error for connectivity 7")
		}
		if _, err := Reconstruct(mk, ms, Connectivity(9)); err == nil {
			t.Fatal("expected error for connectivity 9")
		}
	})

	t.Run("bounds mismatch", func(t *testing.T) {
		bad := grayImage(2, 2, make([]uint8, 4))
		if _, err := Reconstruct(mk, bad, Connect4); err == nil {
			t.Fatal("expected error for differing bounds")
		}
		// Same area, different shape must also be rejected.
		other := grayImage(2, 3, make([]uint8, 6))
		if _, err := Reconstruct(mk, other, Connect4); err == nil {
			t.Fatal("expected error for 3x2 vs 2x3 bounds")
		}
	})
}

// TestReconstructEmpty handles the empty-bounds contract without panicking.
func TestReconstructEmpty(t *testing.T) {
	empty := image.NewRGBA(image.Rect(0, 0, 0, 0))
	for _, conn := range []Connectivity{Connect4, Connect8} {
		out, err := Reconstruct(empty, empty, conn)
		if err != nil {
			t.Fatalf("empty reconstruction: %v", err)
		}
		if !out.Bounds().Empty() {
			t.Fatalf("expected empty result, got %v", out.Bounds())
		}
		if len(out.Pix) != 0 {
			t.Fatalf("expected no pixel bytes, got %d", len(out.Pix))
		}
	}
}

// TestReconstructDoesNotMutateInput guards the value-semantics contract the
// rest of the package relies on.
func TestReconstructDoesNotMutateInput(t *testing.T) {
	w, h := 6, 5
	n := w * h
	markerV := make([]uint8, n)
	maskV := make([]uint8, n)
	rng := rand.New(rand.NewPCG(1, 2))
	for p := range maskV {
		maskV[p] = uint8(rng.IntN(256))
		markerV[p] = uint8(rng.IntN(int(maskV[p]) + 1))
	}
	markerV[0] = maskV[0]
	marker := grayImage(w, h, markerV)
	mask := grayImage(w, h, maskV)
	mc := append([]uint8(nil), marker.Pix...)
	sc := append([]uint8(nil), mask.Pix...)
	if _, err := Reconstruct(marker, mask, Connect8); err != nil {
		t.Fatal(err)
	}
	if !equalBytes(marker.Pix, mc) || !equalBytes(mask.Pix, sc) {
		t.Fatal("Reconstruct mutated one of its inputs")
	}
}

// TestReconstructRasterFacade pins the raster façade to the RGBA result,
// mirroring the façade contract exercised for the other ops.
func TestReconstructRasterFacade(t *testing.T) {
	marker := grayImage(4, 1, []uint8{80, 0, 0, 0})
	mask := grayImage(4, 1, []uint8{100, 100, 100, 100})
	rm := AsRaster(marker)
	sk := AsRaster(mask)
	out, err := ReconstructRaster(rm, sk, Connect4)
	if err != nil {
		t.Fatal(err)
	}
	want, err := Reconstruct(marker, mask, Connect4)
	if err != nil {
		t.Fatal(err)
	}
	if !equalBytes(out.Pix, want.Pix) {
		t.Fatal("raster façade output diverges from the RGBA op")
	}
}

// TestReconstructNonOriginAndDegenerate covers inputs whose Rect.Min is not
// the origin (ToRGBA must compact them), a single pixel, and a vertical
// corridor — the transpose of the horizontal spec example.
func TestReconstructNonOriginAndDegenerate(t *testing.T) {
	mkV := []uint8{80, 0, 0}
	msV := []uint8{100, 100, 100}
	subMk := image.NewRGBA(image.Rect(2, 2, 5, 3))
	for x := 0; x < 3; x++ {
		subMk.SetRGBA(2+x, 2, color.RGBA{mkV[x], mkV[x], mkV[x], 255})
	}
	subMs := image.NewRGBA(image.Rect(7, 9, 10, 10))
	for x := 0; x < 3; x++ {
		subMs.SetRGBA(7+x, 9, color.RGBA{msV[x], msV[x], msV[x], 255})
	}
	if subMk.Rect.Min == (image.Point{}) || subMs.Rect.Min == (image.Point{}) {
		t.Fatal("test setup: inputs must be non-origin")
	}
	out, err := Reconstruct(subMk, subMs, Connect4)
	if err != nil {
		t.Fatal(err)
	}
	if got := grayOf(out); !equalBytes(got, []uint8{80, 80, 80}) {
		t.Fatalf("non-origin: got %v want [80 80 80]", got)
	}

	for _, conn := range []Connectivity{Connect4, Connect8} {
		o, err := Reconstruct(grayImage(1, 1, []uint8{40}), grayImage(1, 1, []uint8{50}), conn)
		if err != nil {
			t.Fatal(err)
		}
		if grayOf(o)[0] != 40 {
			t.Fatalf("single pixel conn %d wrong", conn)
		}
	}

	tallM := grayImage(1, 3, []uint8{0, 80, 0})
	tallS := grayImage(1, 3, []uint8{0, 100, 100})
	to, err := Reconstruct(tallM, tallS, Connect4)
	if err != nil {
		t.Fatal(err)
	}
	if got := grayOf(to); !equalBytes(got, []uint8{0, 80, 80}) {
		t.Fatalf("vertical corridor: got %v want [0 80 80]", got)
	}
}

func equalBytes(a, b []uint8) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// BenchmarkReconstruct measures the hybrid-queue flood at the same size used
// for the Erode/Dilate benchmarks, for each adjacency. The marker is the mask
// minus a constant (clipped), the opening-by-reconstruction seed pattern.
func BenchmarkReconstruct(b *testing.B) {
	mask := benchImage(512, 512)
	marker := image.NewRGBA(mask.Bounds())
	for i := 0; i < len(mask.Pix); i += 4 {
		for c := 0; c < 3; c++ {
			if v := int(mask.Pix[i+c]) - 24; v > 0 {
				marker.Pix[i+c] = uint8(v)
			}
		}
		marker.Pix[i+3] = mask.Pix[i+3]
	}
	for _, conn := range []Connectivity{Connect4, Connect8} {
		b.Run(conn.String(), func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_, _ = Reconstruct(marker, mask, conn)
			}
		})
	}
}
