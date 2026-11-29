package images

import (
	"image"
	"image/color"
	"testing"
)

// putTile copies tile into dst with its top-left corner at (ox, oy).
func putTile(dst, tile *image.RGBA, ox, oy int) {
	for y := 0; y < tile.Bounds().Dy(); y++ {
		for x := 0; x < tile.Bounds().Dx(); x++ {
			dst.SetRGBA(ox+x, oy+y, tile.RGBAAt(x, y))
		}
	}
}

// sceneTex is a deterministic, per-pixel-unique 8-bit value. Distinct
// arguments give distinct values for the coordinate ranges used here, so a
// block match has one exact zero-cost alignment and every other shift costs
// something -- which is what lets a test tell an occlusion (no exact partner)
// apart from a flat region (every shift costs the same).
func sceneTex(a, b int) uint8 {
	v := uint32(a)*2654435761 ^ uint32(b)*40503 ^ uint32(a*b)*2246822519
	v ^= v >> 15
	v *= 2246822519
	v ^= v >> 13
	return uint8(v)
}

// sceneBackground is a fixed, fully opaque, unique-per-pixel backdrop.
func sceneBackground(w, h int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := sceneTex(x, y)
			img.SetRGBA(x, y, color.RGBA{v, v, sceneTex(y, x), 255})
		}
	}
	return img
}

// nearObjectScene builds the specified pair. The same textured block is 24x24
// in both images, placed one pixel further left in the right image, so it sits
// at disparity 1 over its whole face; every background pixel is identical in
// the two images, so the background sits at disparity 0. The block occludes
// exactly the background column immediately to its left in the left image: the
// right camera sees the block there instead, and the left-right consistency
// check must reject it.
func nearObjectScene() (left, right *image.RGBA) {
	const w, h = 40, 32
	bg := sceneBackground(w, h)
	left = image.NewRGBA(bg.Bounds())
	right = image.NewRGBA(bg.Bounds())
	copy(left.Pix, bg.Pix)
	copy(right.Pix, bg.Pix)
	// The block has its own texture, unrelated to the background, so a block
	// pixel never matches a background pixel by accident.
	block := image.NewRGBA(image.Rect(0, 0, 24, 24))
	for y := 0; y < 24; y++ {
		for x := 0; x < 24; x++ {
			block.SetRGBA(x, y, color.RGBA{
				R: sceneTex(x+100, y+1),
				G: sceneTex(x+1, y+100),
				B: sceneTex(x+50, y+50),
				A: 255,
			})
		}
	}
	putTile(left, block, 8, 4)  // left block at x=8..31
	putTile(right, block, 7, 4) // right block at x=7..30
	return left, right
}

func TestStereoDisparityKnownShift(t *testing.T) {
	left, right := nearObjectScene()
	m, err := StereoDisparity(left, right, DisparityOptions{MaxDisparity: 8, Window: 3})
	if err != nil {
		t.Fatal(err)
	}
	// Every pixel in the interior of the block's face sits at disparity 1.
	validNear := 0
	for y := 4; y < 28; y++ {
		for x := 12; x < 28; x++ { // interior of the left block, clear of edges
			d, ok := m.At(x, y)
			if !ok {
				continue
			}
			if d != 1 {
				t.Fatalf("block pixel %d,%d disparity = %d (valid %v), want 1", x, y, d, ok)
			}
			validNear++
		}
	}
	if validNear < 100 {
		t.Fatalf("only %d interior block pixels were valid, expected the whole face", validNear)
	}
	// The background is identical in both images and therefore disparity 0.
	for y := 8; y < 24; y++ {
		for x := 0; x < 40; x++ {
			if x >= 8-2 && x <= 31+2 {
				continue // skip the block and its immediate surroundings
			}
			d, ok := m.At(x, y)
			if !ok {
				continue
			}
			if d != 0 {
				t.Fatalf("background pixel %d,%d disparity = %d, want 0", x, y, d)
			}
		}
	}
}

// TestStereoDisparityOcclusion checks the left-right consistency test on the
// seam where the near block hides background from one camera.
//
// Geometry with the block at left x=8..31 and right x=7..30: the left camera
// sees background in column 7, but the right camera sees the block there, so
// that background pixel is occluded and its two directions must disagree. A
// 1x1 window is used so the per-pixel cost is exact and the disagreement is
// unambiguous (a wide window smears across the seam, which is expected of
// windowed matching and not what this test is about). To the right of the
// block (left column 32 and beyond) both cameras see the same background, so
// those pixels remain valid -- the test asserts both sides, not just that
// something was rejected.
func TestStereoDisparityOcclusion(t *testing.T) {
	left, right := nearObjectScene()
	m, err := StereoDisparity(left, right, DisparityOptions{MaxDisparity: 4, Window: 1})
	if err != nil {
		t.Fatal(err)
	}
	occluded := 0
	for y := 4; y < 28; y++ {
		if _, ok := m.At(7, y); ok {
			t.Fatalf("occluded background pixel 7,%d reported valid", y)
		}
		occluded++
		// The background one column to the right of the block is visible to
		// both cameras and must stay valid at disparity 0.
		if d, ok := m.At(32, y); !ok || d != 0 {
			t.Fatalf("unoccluded background 32,%d = %d (valid %v), want 0 true", y, d, ok)
		}
	}
	if occluded == 0 {
		t.Fatal("the block's vertical span was empty; scene setup is wrong")
	}
}

func TestStereoDisparityFlatFieldIsDeterministic(t *testing.T) {
	// A flat pair carries no texture: every shift scores zero, ties resolve to
	// disparity 0, and the result is still defined (not invalid) in the
	// interior. Running it twice must agree exactly.
	left := solid(12, 10, color.RGBA{90, 90, 90, 255})
	right := solid(12, 10, color.RGBA{90, 90, 90, 255})
	a, err := StereoDisparity(left, right, DisparityOptions{MaxDisparity: 3, Window: 3})
	if err != nil {
		t.Fatal(err)
	}
	b, err := StereoDisparity(left, right, DisparityOptions{MaxDisparity: 3, Window: 3})
	if err != nil {
		t.Fatal(err)
	}
	for i := range a.Disparity {
		if a.Disparity[i] != b.Disparity[i] || a.Valid[i] != b.Valid[i] {
			t.Fatalf("flat field not deterministic at %d: %v vs %v", i, a.Disparity[i], b.Disparity[i])
		}
	}
	// Interior valid pixels report the tie-break shift of 0.
	mid := a.Disparity[5*12+6]
	if !a.Valid[5*12+6] || mid != 0 {
		t.Fatalf("flat interior = %d (valid %v), want 0 true", mid, a.Valid[5*12+6])
	}
}

func TestStereoDisparityTransparentIsInvalid(t *testing.T) {
	// A transparent hole in an otherwise textured image must not acquire a
	// disparity: there is no surface there.
	left := benchImage(16, 16)
	right := benchImage(16, 16)
	for y := 6; y < 10; y++ {
		for x := 6; x < 10; x++ {
			left.SetRGBA(x, y, color.RGBA{0, 0, 0, 0})
		}
	}
	m, err := StereoDisparity(left, right, DisparityOptions{MaxDisparity: 3, Window: 3})
	if err != nil {
		t.Fatal(err)
	}
	for y := 6; y < 10; y++ {
		for x := 6; x < 10; x++ {
			if _, ok := m.At(x, y); ok {
				t.Fatalf("transparent pixel %d,%d reported valid", x, y)
			}
		}
	}
}

func TestStereoDisparityBordersInvalid(t *testing.T) {
	// With max disparity d and window radius r, a pixel is only valid when a
	// full window fits around it in both images: x in [r, w-r) for the left
	// pixel, and the chosen right centre x-d in [r, w-r) as well. The four
	// corner pixels can never satisfy that, so they are always invalid.
	left, right := nearObjectScene()
	m, err := StereoDisparity(left, right, DisparityOptions{MaxDisparity: 8, Window: 5})
	if err != nil {
		t.Fatal(err)
	}
	w, h := m.Width, m.Height
	for _, p := range [][2]int{{0, 0}, {w - 1, 0}, {0, h - 1}, {w - 1, h - 1}} {
		if _, ok := m.At(p[0], p[1]); ok {
			t.Fatalf("corner %v reported valid; a full window cannot fit there", p)
		}
	}
}

func TestStereoDisparityNonZeroBounds(t *testing.T) {
	// A sub-image anchored away from the origin must be handled in its own
	// coordinate space, exactly like an origin-anchored image of the same size.
	left, right := nearObjectScene()
	// Reanchor both into larger canvases at (5, 7), keeping the same pixels.
	lo := image.NewRGBA(image.Rect(5, 7, 5+40, 7+32))
	ro := image.NewRGBA(image.Rect(3, 9, 3+40, 9+32))
	for y := 0; y < 32; y++ {
		for x := 0; x < 40; x++ {
			lo.SetRGBA(5+x, 7+y, left.RGBAAt(x, y))
			ro.SetRGBA(3+x, 9+y, right.RGBAAt(x, y))
		}
	}
	base, err := StereoDisparity(left, right, DisparityOptions{MaxDisparity: 6, Window: 3})
	if err != nil {
		t.Fatal(err)
	}
	shifted, err := StereoDisparity(lo, ro, DisparityOptions{MaxDisparity: 6, Window: 3})
	if err != nil {
		t.Fatal(err)
	}
	if shifted.Width != base.Width || shifted.Height != base.Height {
		t.Fatalf("shifted map %dx%d, want %dx%d", shifted.Width, shifted.Height, base.Width, base.Height)
	}
	for i := range base.Disparity {
		if base.Disparity[i] != shifted.Disparity[i] || base.Valid[i] != shifted.Valid[i] {
			t.Fatalf("non-zero bounds changed result at %d: %d/%v vs %d/%v",
				i, base.Disparity[i], base.Valid[i], shifted.Disparity[i], shifted.Valid[i])
		}
	}
}

func TestStereoDisparityErrors(t *testing.T) {
	a := solid(10, 8, color.RGBA{1, 2, 3, 255})
	cases := []struct {
		name string
		l, r image.Image
		opt  DisparityOptions
	}{
		{"zero-max", a, a, DisparityOptions{MaxDisparity: 0, Window: 3}},
		{"neg-max", a, a, DisparityOptions{MaxDisparity: -1, Window: 3}},
		{"zero-window", a, a, DisparityOptions{MaxDisparity: 3, Window: 0}},
		{"even-window", a, a, DisparityOptions{MaxDisparity: 3, Window: 4}},
		{"size-mismatch", a, solid(9, 8, color.RGBA{}), DisparityOptions{MaxDisparity: 3, Window: 3}},
		{"empty", image.NewRGBA(image.Rect(0, 0, 0, 0)), image.NewRGBA(image.Rect(0, 0, 0, 0)),
			DisparityOptions{MaxDisparity: 3, Window: 3}},
	}
	for _, c := range cases {
		if _, err := StereoDisparity(c.l, c.r, c.opt); err == nil {
			t.Fatalf("%s: expected an error", c.name)
		}
	}
}

func TestStereoDisparityDoesNotMutateInput(t *testing.T) {
	left, right := nearObjectScene()
	lp := make([]uint8, len(left.Pix))
	rp := make([]uint8, len(right.Pix))
	copy(lp, left.Pix)
	copy(rp, right.Pix)
	if _, err := StereoDisparity(left, right, DisparityOptions{MaxDisparity: 5, Window: 3}); err != nil {
		t.Fatal(err)
	}
	for i := range lp {
		if left.Pix[i] != lp[i] || right.Pix[i] != rp[i] {
			t.Fatalf("input mutated at byte %d", i)
		}
	}
}

func TestStereoDisparityMaxClampedToWidth(t *testing.T) {
	// A max disparity at or beyond the width must not read out of bounds; it is
	// clamped to width-1 and the call returns a valid map.
	left := benchImage(8, 6)
	right := benchImage(8, 6)
	if _, err := StereoDisparity(left, right, DisparityOptions{MaxDisparity: 1000, Window: 3}); err != nil {
		t.Fatalf("over-wide max disparity should clamp, got %v", err)
	}
}

func TestDisparityImage(t *testing.T) {
	left, right := nearObjectScene()
	m, err := StereoDisparity(left, right, DisparityOptions{MaxDisparity: 8, Window: 3})
	if err != nil {
		t.Fatal(err)
	}
	img := DisparityImage(m, 8)
	if img.Bounds().Dx() != m.Width || img.Bounds().Dy() != m.Height {
		t.Fatalf("render bounds %v wrong", img.Bounds())
	}
	for i := 0; i < m.Width*m.Height; i++ {
		c := img.RGBAAt(i%m.Width, i/m.Width)
		if !m.Valid[i] {
			if c.A != 0 {
				t.Fatalf("invalid pixel %d rendered opaque", i)
			}
			continue
		}
		want := uint8((m.Disparity[i]*255 + 4) / 8)
		if c.R != want || c.A != 255 {
			t.Fatalf("pixel %d rendered %v, want grey %d", i, c, want)
		}
	}
}

func TestDisparityImageBadMax(t *testing.T) {
	m := &DisparityMap{Width: 4, Height: 1, Disparity: make([]int, 4), Valid: make([]bool, 4)}
	m.Disparity[0], m.Valid[0] = 1, true
	// A non-positive max is treated as 1 rather than dividing by zero.
	img := DisparityImage(m, 0)
	if c := img.RGBAAt(0, 0); c.R != 255 || c.A != 255 {
		t.Fatalf("clamped render = %v, want 255 grey", c)
	}
	// A max larger than the width clamps to width-1 (here 3).
	big := DisparityImage(m, 99)
	if c := big.RGBAAt(0, 0); c.R != 85 {
		t.Fatalf("width-clamped render = %v, want 85", c)
	}
}

func TestStereoDisparityShorthand(t *testing.T) {
	// Disparity must agree with StereoDisparity for the same options.
	left, right := nearObjectScene()
	full, err := StereoDisparity(left, right, DisparityOptions{MaxDisparity: 6, Window: 3})
	if err != nil {
		t.Fatal(err)
	}
	short, err := Disparity(left, right, 6, 3)
	if err != nil {
		t.Fatal(err)
	}
	for i := range full.Disparity {
		if full.Disparity[i] != short.Disparity[i] || full.Valid[i] != short.Valid[i] {
			t.Fatalf("Disparity and StereoDisparity disagree at %d", i)
		}
	}
}

func TestDisparityMapAtPanicsOutOfRange(t *testing.T) {
	m := &DisparityMap{Width: 2, Height: 2, Disparity: make([]int, 4), Valid: make([]bool, 4)}
	for _, p := range [][2]int{{-1, 0}, {2, 0}, {0, -1}, {0, 2}} {
		func() {
			defer func() {
				if recover() == nil {
					t.Fatalf("At%v did not panic", p)
				}
			}()
			m.At(p[0], p[1])
		}()
	}
}

func BenchmarkStereoDisparity(b *testing.B) {
	left := benchImage(256, 256)
	right := benchImage(256, 256)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = StereoDisparity(left, right, DisparityOptions{MaxDisparity: 16, Window: 5})
	}
}
