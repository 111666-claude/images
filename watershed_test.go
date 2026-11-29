package images

import (
	"image"
	"image/color"
	"testing"
)

// grayImage builds an origin-anchored *image.Gray of size w by h from a
// densely packed pixel slice.
func grayImage(w, h int, pix []uint8) *image.Gray {
	g := image.NewGray(image.Rect(0, 0, w, h))
	copy(g.Pix, pix)
	return g
}

// TestWatershedRidge1D floods a one-dimensional terrain with a basin at each
// end and a tall ridge in the middle: heights 10 5 10 30 255 30 10 5 10 with
// seed 1 in the left basin and seed 2 in the right one. The left marker claims
// everything up to and including the ridge crest (it reaches the crest first
// because its front arrives at the 30-slope one insertion earlier), the right
// marker claims the rest, and the watershed line falls on the crest pair.
func TestWatershedRidge1D(t *testing.T) {
	height := grayImage(9, 1, []uint8{10, 5, 10, 30, 255, 30, 10, 5, 10})
	seeds := image.NewGray(image.Rect(0, 0, 9, 1))
	seeds.Pix[1] = 1
	seeds.Pix[7] = 2

	labels, boundary, err := Watershed(height, seeds, nil)
	if err != nil {
		t.Fatal(err)
	}
	wantLabels := []uint8{1, 1, 1, 1, 1, 2, 2, 2, 2}
	wantBoundary := []uint8{0, 0, 0, 0, 255, 255, 0, 0, 0}
	for x := range wantLabels {
		if labels.Pix[x] != wantLabels[x] {
			t.Fatalf("labels[%d] = %d, want %d (full row %v)", x, labels.Pix[x], wantLabels[x], labels.Pix)
		}
		if boundary.Pix[x] != wantBoundary[x] {
			t.Fatalf("boundary[%d] = %d, want %d (full row %v)", x, boundary.Pix[x], wantBoundary[x], boundary.Pix)
		}
	}
}

// TestWatershedDeterministicOnPlateau runs the same flat-terrain segmentation
// twice and requires bit-identical results: equal-height ties must resolve the
// same way on every run.
func TestWatershedDeterministicOnPlateau(t *testing.T) {
	const w, h = 12, 7
	height := grayImage(w, h, make([]uint8, w*h)) // perfectly flat
	seeds := image.NewGray(image.Rect(0, 0, w, h))
	seeds.Pix[3*w+2] = 1
	seeds.Pix[3*w+9] = 2
	seeds.Pix[5*w+5] = 3

	l1, b1, err := Watershed(height, seeds, nil)
	if err != nil {
		t.Fatal(err)
	}
	l2, b2, err := Watershed(height, seeds, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i := range l1.Pix {
		if l1.Pix[i] != l2.Pix[i] || b1.Pix[i] != b2.Pix[i] {
			t.Fatalf("run mismatch at pixel %d: (%d,%d) vs (%d,%d)", i, l1.Pix[i], b1.Pix[i], l2.Pix[i], b2.Pix[i])
		}
	}
	// On a flat image every pixel is claimed by some seed.
	for i, v := range l1.Pix {
		if v == 0 {
			t.Fatalf("pixel %d left unlabelled on a flat, maskless image", i)
		}
	}
}

// TestWatershedNonZeroBounds feeds images whose Bounds do not start at the
// origin and checks the flood still lines up, with origin-anchored results.
func TestWatershedNonZeroBounds(t *testing.T) {
	rect := image.Rect(4, 3, 4+9, 3+1)
	height := image.NewGray(rect)
	copy(height.Pix, []uint8{10, 5, 10, 30, 255, 30, 10, 5, 10})
	seeds := image.NewGray(rect)
	seeds.Pix[1] = 1
	seeds.Pix[7] = 2

	labels, _, err := Watershed(height, seeds, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := labels.Bounds(); got != image.Rect(0, 0, 9, 1) {
		t.Fatalf("labels bounds = %v, want origin-anchored 9x1", got)
	}
	want := []uint8{1, 1, 1, 1, 1, 2, 2, 2, 2}
	for x := range want {
		if labels.Pix[x] != want[x] {
			t.Fatalf("labels[%d] = %d, want %d", x, labels.Pix[x], want[x])
		}
	}
}

// TestWatershedEmptySeeds checks that a seed image with no markers floods
// nothing and is not an error.
func TestWatershedEmptySeeds(t *testing.T) {
	height := grayImage(5, 4, []uint8{
		1, 2, 3, 4, 5,
		5, 4, 3, 2, 1,
		1, 1, 2, 2, 3,
		3, 2, 1, 0, 0,
	})
	seeds := image.NewGray(image.Rect(0, 0, 5, 4))
	labels, boundary, err := Watershed(height, seeds, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range labels.Pix {
		if v != 0 || boundary.Pix[i] != 0 {
			t.Fatalf("pixel %d: got label %d boundary %d, want both zero", i, v, boundary.Pix[i])
		}
	}
}

// TestWatershedSeedOutsideMask requires an error when a seed pixel is masked
// out.
func TestWatershedSeedOutsideMask(t *testing.T) {
	height := grayImage(4, 1, []uint8{0, 0, 0, 0})
	seeds := grayImage(4, 1, []uint8{0, 1, 0, 0})
	mask := grayImage(4, 1, []uint8{255, 0, 255, 255}) // seed at x=1 masked out
	if _, _, err := Watershed(height, seeds, mask); err == nil {
		t.Fatal("expected an error for a seed outside the mask, got nil")
	}
}

// TestWatershedMaskBlocksFlood checks that a masked-out wall stops the flood:
// the far side has no seed of its own and stays unlabelled.
func TestWatershedMaskBlocksFlood(t *testing.T) {
	height := grayImage(5, 1, []uint8{0, 0, 0, 0, 0})
	seeds := grayImage(5, 1, []uint8{1, 0, 0, 0, 0})
	mask := grayImage(5, 1, []uint8{255, 255, 0, 255, 255})
	labels, boundary, err := Watershed(height, seeds, mask)
	if err != nil {
		t.Fatal(err)
	}
	want := []uint8{1, 1, 0, 0, 0}
	for x := range want {
		if labels.Pix[x] != want[x] {
			t.Fatalf("labels[%d] = %d, want %d (row %v)", x, labels.Pix[x], want[x], labels.Pix)
		}
		if boundary.Pix[x] != 0 {
			t.Fatalf("boundary[%d] = %d, want 0: masked pixels are not region borders", x, boundary.Pix[x])
		}
	}
}

// TestWatershedAdjacentSeedConflict plants two different labels side by side
// on a flat image: both must survive, each claims its own half, and the line
// between them is the boundary.
func TestWatershedAdjacentSeedConflict(t *testing.T) {
	height := grayImage(4, 1, []uint8{7, 7, 7, 7})
	seeds := grayImage(4, 1, []uint8{0, 1, 2, 0})
	labels, boundary, err := Watershed(height, seeds, nil)
	if err != nil {
		t.Fatal(err)
	}
	wantLabels := []uint8{1, 1, 2, 2}
	wantBoundary := []uint8{0, 255, 255, 0}
	for x := range wantLabels {
		if labels.Pix[x] != wantLabels[x] {
			t.Fatalf("labels[%d] = %d, want %d", x, labels.Pix[x], wantLabels[x])
		}
		if boundary.Pix[x] != wantBoundary[x] {
			t.Fatalf("boundary[%d] = %d, want %d", x, boundary.Pix[x], wantBoundary[x])
		}
	}
}

// TestWatershedNarrow exercises degenerate 1-pixel-wide and 1-pixel-tall
// geometries, including a single pixel.
func TestWatershedNarrow(t *testing.T) {
	for _, wh := range [][2]int{{1, 1}, {1, 6}, {6, 1}, {2, 2}} {
		w, h := wh[0], wh[1]
		height := image.NewGray(image.Rect(0, 0, w, h))
		for i := range height.Pix {
			height.Pix[i] = uint8(i * 3)
		}
		seeds := image.NewGray(image.Rect(0, 0, w, h))
		seeds.Pix[0] = 1
		if len(seeds.Pix) > 1 {
			seeds.Pix[len(seeds.Pix)-1] = 2
		}
		labels, _, err := Watershed(height, seeds, nil)
		if err != nil {
			t.Fatalf("%dx%d: %v", w, h, err)
		}
		if labels.Pix[0] != 1 || labels.Pix[len(labels.Pix)-1] != uint8(min(len(seeds.Pix), 2)) {
			t.Fatalf("%dx%d: corner labels = %d,%d, want 1,%d", w, h, labels.Pix[0], labels.Pix[len(labels.Pix)-1], min(len(seeds.Pix), 2))
		}
		for i, v := range labels.Pix {
			if v == 0 {
				t.Fatalf("%dx%d: pixel %d unlabelled", w, h, i)
			}
		}
	}
}

// TestWatershedBoundsMismatch checks the bounds validation of seeds and mask.
func TestWatershedBoundsMismatch(t *testing.T) {
	height := grayImage(4, 4, make([]uint8, 16))
	seeds := grayImage(4, 4, make([]uint8, 16))
	if _, _, err := Watershed(height, image.NewGray(image.Rect(0, 0, 3, 4)), nil); err == nil {
		t.Fatal("expected an error for mismatched seeds bounds")
	}
	if _, _, err := Watershed(height, seeds, image.NewGray(image.Rect(1, 0, 5, 4))); err == nil {
		t.Fatal("expected an error for mismatched mask bounds")
	}
	if _, _, err := Watershed(height, nil, nil); err == nil {
		t.Fatal("expected an error for nil seeds")
	}
}

// TestWatershedDoesNotMutateInputs snapshots the height map and the seeds
// (the height as an origin-anchored *image.RGBA, so ToRGBA aliases it and any
// write through would be visible) and requires both to be byte-identical
// after the call.
func TestWatershedDoesNotMutateInputs(t *testing.T) {
	height := image.NewRGBA(image.Rect(0, 0, 6, 5))
	for i := range height.Pix {
		height.Pix[i] = uint8(i * 7)
	}
	seeds := image.NewGray(image.Rect(0, 0, 6, 5))
	seeds.Pix[0] = 1
	seeds.Pix[len(seeds.Pix)-1] = 2
	mask := image.NewGray(image.Rect(0, 0, 6, 5))
	for i := range mask.Pix {
		mask.Pix[i] = 255
	}
	hb := append([]uint8(nil), height.Pix...)
	sb := append([]uint8(nil), seeds.Pix...)
	mb := append([]uint8(nil), mask.Pix...)

	if _, _, err := Watershed(height, seeds, mask); err != nil {
		t.Fatal(err)
	}
	for i := range hb {
		if height.Pix[i] != hb[i] {
			t.Fatalf("height pixel byte %d changed: %d -> %d", i, hb[i], height.Pix[i])
		}
	}
	for i := range sb {
		if seeds.Pix[i] != sb[i] || mask.Pix[i] != mb[i] {
			t.Fatalf("seeds/mask byte %d changed", i)
		}
	}
}

// TestWatershedColorHeightMap confirms the height map is reduced to luminance:
// a pure red step and a pure green step of the same 8-bit value weigh
// differently under Rec. 601, so the flood must see them as different heights.
func TestWatershedColorHeightMap(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 3, 1))
	img.Set(0, 0, color.RGBA{R: 100, A: 255})
	img.Set(1, 0, color.RGBA{G: 100, A: 255})
	img.Set(2, 0, color.RGBA{B: 100, A: 255})
	seeds := grayImage(3, 1, []uint8{1, 0, 2})
	labels, _, err := Watershed(img, seeds, nil)
	if err != nil {
		t.Fatal(err)
	}
	// Green (0.587*100 ≈ 59) towers over red (≈ 30) and blue (≈ 11): the blue
	// seed's front is lower and claims the middle pixel first.
	if labels.Pix[1] != 2 {
		t.Fatalf("middle pixel label = %d, want 2 (lowest front wins)", labels.Pix[1])
	}
}
