package images

import (
	"errors"
	"image"
	"image/color"
	"math"
	"strings"
	"testing"
)

// grayOf returns an origin-anchored w*h opaque grey image from a per-pixel
// luminance function.
func grayOf(w, h int, f func(x, y int) uint8) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := f(x, y)
			img.SetRGBA(x, y, color.RGBA{v, v, v, 255})
		}
	}
	return img
}

// oracleLuma is the documented coverage-weighted Rec. 601 luminance, written
// independently of the implementation.
func oracleLuma(img *image.RGBA, x, y int) float64 {
	i := img.PixOffset(x, y)
	a := float64(img.Pix[i+3]) / 255
	return a * (0.299*float64(img.Pix[i]) + 0.587*float64(img.Pix[i+1]) + 0.114*float64(img.Pix[i+2]))
}

// oracleBits evaluates the expected descriptor from the sampling pattern and
// its documented rotation, using byte-at-a-time sampling separate from the
// implementation.
func oracleBits(t *testing.T, img *image.RGBA, kp Keypoint, pairs []SamplePair) []byte {
	t.Helper()
	theta := kp.Angle * math.Pi / 180
	sin, cos := math.Sincos(theta)
	sample := func(p image.Point) float64 {
		x := kp.X + int(math.Round(cos*float64(p.X)-sin*float64(p.Y)))
		y := kp.Y + int(math.Round(sin*float64(p.X)+cos*float64(p.Y)))
		b := img.Bounds()
		if x < 0 || y < 0 || x >= b.Dx() || y >= b.Dy() {
			t.Fatalf("oracle sample (%d,%d) outside %v", x, y, b)
		}
		return oracleLuma(img, x, y)
	}
	out := make([]byte, (len(pairs)+7)/8)
	for i, p := range pairs {
		if sample(p.A) > sample(p.B) {
			out[i>>3] |= 1 << uint(i&7)
		}
	}
	return out
}

func TestDescriptorPatternGolden(t *testing.T) {
	// SplitMix64 is fully specified, so the pattern is a golden value: these
	// pairs pin the generator, the modulo reduction and the redraw rule.
	got, err := DescriptorPattern(DescriptorConfig{Bits: 8, PatchRadius: 2, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	want := []SamplePair{
		{A: image.Pt(-2, 2), B: image.Pt(-2, -2)},
		{A: image.Pt(-1, 1), B: image.Pt(-2, 1)},
		{A: image.Pt(-2, -2), B: image.Pt(0, -2)},
		{A: image.Pt(2, 0), B: image.Pt(-1, 2)},
		{A: image.Pt(-2, -1), B: image.Pt(2, 0)},
		{A: image.Pt(-1, 2), B: image.Pt(-2, -1)},
		{A: image.Pt(1, 2), B: image.Pt(2, -1)},
		{A: image.Pt(-1, 2), B: image.Pt(-1, 0)},
	}
	if len(got) != len(want) {
		t.Fatalf("pattern length = %d, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("pattern[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestDescriptorPatternStableAndPrefix(t *testing.T) {
	cfg := DescriptorConfig{Bits: 64, PatchRadius: 4, Seed: 42}
	a, err := DescriptorPattern(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b, err := DescriptorPattern(cfg)
	if err != nil {
		t.Fatal(err)
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("pattern not reproducible at %d: %v != %v", i, a[i], b[i])
		}
	}
	// Widening a descriptor keeps every earlier bit, so a short descriptor is
	// exactly the prefix of a long one from the same configuration.
	short, err := DescriptorPattern(DescriptorConfig{Bits: 16, PatchRadius: 4, Seed: 42})
	if err != nil {
		t.Fatal(err)
	}
	for i := range short {
		if short[i] != a[i] {
			t.Fatalf("prefix mismatch at %d: %v != %v", i, short[i], a[i])
		}
	}
	// A different seed must produce a different pattern.
	other, err := DescriptorPattern(DescriptorConfig{Bits: 64, PatchRadius: 4, Seed: 43})
	if err != nil {
		t.Fatal(err)
	}
	same := 0
	for i := range a {
		if a[i] == other[i] {
			same++
		}
	}
	if same == len(a) {
		t.Fatal("different seeds produced the identical pattern")
	}
	for _, p := range a {
		for _, q := range []image.Point{p.A, p.B} {
			if q.X < -4 || q.X > 4 || q.Y < -4 || q.Y > 4 {
				t.Fatalf("sample %v outside radius 4", q)
			}
		}
		if p.A == p.B {
			t.Fatalf("degenerate pair %v", p)
		}
	}
}

func TestDefaultDescriptorConfig(t *testing.T) {
	cfg := DefaultDescriptorConfig()
	if cfg.Bits != 256 || cfg.Bits/8 != 32 {
		t.Fatalf("default bits = %d, want 256 (32 bytes)", cfg.Bits)
	}
	if err := cfg.validate(); err != nil {
		t.Fatalf("default config invalid: %v", err)
	}
}

func TestBinaryDescriptorManualBits(t *testing.T) {
	// A 5x5 image, keypoint at its centre, radius 2, seed 1. The golden pattern
	// above then indexes only real pixels. Two vertical bright/dark blocks: the
	// left two columns (absolute x 0,1) are bright, the rest black. With the
	// documented luma and rotation of zero this makes exactly bits 2 and 4 set.
	const v = 200
	img := grayOf(5, 5, func(x, y int) uint8 {
		if x <= 1 {
			return v
		}
		return 0
	})
	cfg := DescriptorConfig{Bits: 8, PatchRadius: 2, Seed: 1}
	got, err := BinaryDescriptor(img, Keypoint{X: 2, Y: 2}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 {
		t.Fatalf("descriptor is %d bytes, want 1", len(got))
	}
	if got[0] != 0x14 {
		t.Fatalf("descriptor = %#02x, want 0x14 (bits 2 and 4)", got[0])
	}
	// The same facts, bit by bit, from coordinates written out by hand: bit 2
	// compares absolute (0,0) bright against (2,0) dark, and bit 4 compares
	// (0,1) bright against (4,2) dark. Every other pair compares equal levels.
	if got[0]&(1<<2) == 0 || got[0]&(1<<4) == 0 {
		t.Fatalf("bits 2 and 4 must be set, got %08b", got[0])
	}
	if got[0]&^byte(1<<2|1<<4) != 0 {
		t.Fatalf("unexpected extra bits in %08b", got[0])
	}
	// Inverting swaps every pair's two levels. Pairs 2 and 4 were strictly
	// ordered bright-then-dark and become dark-then-bright, so they clear;
	// pair 3 was ordered the other way (dark then bright) and now sets; the
	// remaining pairs compared equal (a tie, bit 0) and still tie, so their
	// bits stay 0. The tie bits prove a tie compares as 0 rather than being
	// guessed either way.
	inverted := Invert(img)
	inv, err := BinaryDescriptor(inverted, Keypoint{X: 2, Y: 2}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if inv[0] != 0x08 {
		t.Fatalf("inverted descriptor = %#02x, want 0x08 (only bit 3)", inv[0])
	}
	// A strictly increasing horizontal ramp gives every pair a strict order
	// (radius 2, seed 5: no pair shares an x offset, so no comparison ties), and
	// inversion reverses every order. The descriptors must then be exact bitwise
	// complements, pinning the comparison direction in both directions rather
	// than only on the ties above.
	rampCfg := DescriptorConfig{Bits: 8, PatchRadius: 2, Seed: 5}
	rampPairs := mustPattern(t, rampCfg)
	ramp := grayOf(9, 9, func(x, y int) uint8 { return uint8(20 * x) })
	var wantRamp byte
	for i, p := range rampPairs {
		if p.A.X > p.B.X {
			wantRamp |= 1 << uint(i&7)
		}
	}
	fwd, err := BinaryDescriptor(ramp, Keypoint{X: 4, Y: 4}, rampCfg)
	if err != nil {
		t.Fatal(err)
	}
	if fwd[0] != wantRamp {
		t.Fatalf("ramp descriptor = %08b, want %08b", fwd[0], wantRamp)
	}
	back, err := BinaryDescriptor(Invert(ramp), Keypoint{X: 4, Y: 4}, rampCfg)
	if err != nil {
		t.Fatal(err)
	}
	if back[0] != ^fwd[0] {
		t.Fatalf("inverted ramp descriptor = %08b, want complement of %08b", back[0], fwd[0])
	}
}

func TestBinaryDescriptorBitOrder(t *testing.T) {
	// A horizontal brightness ramp with a vertical step at the keypoint column:
	// bit i is set exactly when pair i's A sample lies on the bright side and
	// B on the dark side. This pins both the per-pair result and the LSB-first
	// packing, since the expected byte is assembled by hand from the pattern.
	const w, h, half = 21, 21, 10
	img := grayOf(w, h, func(x, y int) uint8 {
		if x < half {
			return 255
		}
		return 0
	})
	for _, bits := range []int{8, 16, 64} {
		cfg := DescriptorConfig{Bits: bits, PatchRadius: 6, Seed: 7}
		pairs, err := DescriptorPattern(cfg)
		if err != nil {
			t.Fatal(err)
		}
		got, err := BinaryDescriptor(img, Keypoint{X: half, Y: half}, cfg)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != bits/8 {
			t.Fatalf("bits=%d: descriptor length %d, want %d", bits, len(got), bits/8)
		}
		var wantByte []byte
		wantByte = make([]byte, bits/8)
		for i, p := range pairs {
			// The origin of the keypoint is on the dark side; "bright" means
			// the offset's x is negative enough to reach the left half.
			aBright := half+p.A.X < half
			bBright := half+p.B.X < half
			if aBright && !bBright {
				wantByte[i>>3] |= 1 << uint(i&7)
			}
		}
		for i := range wantByte {
			if got[i] != wantByte[i] {
				t.Fatalf("bits=%d: byte %d = %08b, want %08b", bits, i, got[i], wantByte[i])
			}
		}
		// And the descriptor must agree with an independent sampler.
		oracle := oracleBits(t, img, Keypoint{X: half, Y: half}, pairs)
		if string(got) != string(oracle) {
			t.Fatalf("bits=%d: descriptor %x != oracle %x", bits, got, oracle)
		}
	}
}

func TestBinaryDescriptorLumaWeights(t *testing.T) {
	// Brightness must be Rec. 601 luminance, not a single channel: a pure red
	// pixel (luma 76.2) is brighter than a pure blue one (luma 29.1) even
	// though neither is grey. Radius 3, seed 5 puts every A sample at a
	// distinct point from every B sample, so each can be painted one colour
	// without a point playing both roles.
	cfg := DescriptorConfig{Bits: 8, PatchRadius: 3, Seed: 5}
	pairs := mustPattern(t, cfg)
	role := map[image.Point]int{}
	for _, p := range pairs {
		if r, ok := role[p.A]; ok && r != 1 {
			t.Fatalf("sample %v is both an A and a B point", p.A)
		}
		role[p.A] = 1
		if r, ok := role[p.B]; ok && r != 2 {
			t.Fatalf("sample %v is both an A and a B point", p.B)
		}
		role[p.B] = 2
	}
	img := solid(7, 7, color.RGBA{0, 0, 0, 255})
	for p, r := range role {
		switch r {
		case 1:
			img.SetRGBA(3+p.X, 3+p.Y, color.RGBA{255, 0, 0, 255})
		case 2:
			img.SetRGBA(3+p.X, 3+p.Y, color.RGBA{0, 0, 255, 255})
		}
	}
	// Painting black everywhere else keeps achromatic pixels at luma 0, below
	// both colours, so no unrelated comparison can be set.
	got, err := BinaryDescriptor(img, Keypoint{X: 3, Y: 3}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	oracle := oracleBits(t, img, Keypoint{X: 3, Y: 3}, pairs)
	if string(got) != string(oracle) {
		t.Fatalf("luma descriptor %x != oracle %x", got, oracle)
	}
	for i := 0; i < cfg.Bits; i++ {
		if got[i>>3]&(1<<uint(i&7)) == 0 {
			t.Fatalf("bit %d clear: red should read brighter than blue", i)
		}
	}
	// If intensity were taken from the red channel alone, blue (R=0) and the
	// black background (R=0) would tie at 0 and blue would tie red's B sample;
	// the luminance sum distinguishes all three. Painting a green A instead of
	// red must still beat the blue B (luma 149.7 > 29.1).
	for p, r := range role {
		if r == 1 {
			img.SetRGBA(3+p.X, 3+p.Y, color.RGBA{0, 255, 0, 255})
		}
	}
	green, err := BinaryDescriptor(img, Keypoint{X: 3, Y: 3}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != string(green) {
		t.Fatalf("green A (%08b) differs from red A (%08b) though both are brighter than blue", green[0], got[0])
	}
}

func TestBinaryDescriptorRotationQuarterTurns(t *testing.T) {
	// A synthetic, non-symmetric luminance field. Its 90-degree rotations are
	// exact permutations (integer offsets, cos/sin exact up to rounding), so the
	// descriptor read from the rotated image at the turned keypoint must equal
	// the original byte for byte - distance zero - while the unturned read of
	// the same rotated image must differ.
	const size = 65
	org := grayOf(size, size, func(x, y int) uint8 {
		return uint8((37*x + 91*y + 11*(x*y%17)) % 256)
	})
	cfg := DescriptorConfig{Bits: 128, PatchRadius: 8, Seed: 99}
	kp := Keypoint{X: 32, Y: 32}
	base, err := BinaryDescriptor(org, kp, cfg)
	if err != nil {
		t.Fatal(err)
	}
	for _, angle := range []float64{90, 180, 270} {
		rot := rotateImageAbout(org, kp.X, kp.Y, angle)
		turned, err := BinaryDescriptor(rot, Keypoint{X: kp.X, Y: kp.Y, Angle: angle}, cfg)
		if err != nil {
			t.Fatalf("angle %g: %v", angle, err)
		}
		d, err := HammingDistance(base, turned)
		if err != nil {
			t.Fatal(err)
		}
		if d != 0 {
			t.Fatalf("angle %g: distance %d, want 0 (rotation not followed)", angle, d)
		}
		// Reading the rotated image without the orientation gives a different
		// descriptor on this asymmetric field, so the zero above is not a
		// coincidence of a rotation-invariant pattern.
		unturned, err := BinaryDescriptor(rot, kp, cfg)
		if err != nil {
			t.Fatal(err)
		}
		d, err = HammingDistance(base, unturned)
		if err != nil {
			t.Fatal(err)
		}
		if d == 0 {
			t.Fatalf("angle %g: unturned descriptor identical to the original", angle)
		}
	}
	// Offset angles are not exact permutations of the pixel grid, but a
	// descriptor read in the wrong direction must differ substantially.
	wrong, err := BinaryDescriptor(org, Keypoint{X: kp.X, Y: kp.Y, Angle: 45}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	d, err := HammingDistance(base, wrong)
	if err != nil {
		t.Fatal(err)
	}
	if d == 0 {
		t.Fatal("45-degree orientation produced the unrotated descriptor")
	}
}

// rotateImageAbout returns src rotated by angle degrees about (cx, cy) with
// nearest-pixel sampling, using the inverse of the descriptor's documented
// offset rotation. For quarter turns this is an exact integer permutation.
func rotateImageAbout(src *image.RGBA, cx, cy int, angle float64) *image.RGBA {
	b := src.Bounds()
	dst := image.NewRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	theta := angle * math.Pi / 180
	sin, cos := math.Sincos(theta)
	for y := 0; y < b.Dy(); y++ {
		for x := 0; x < b.Dx(); x++ {
			// Apply the inverse rotation to the destination offset so the
			// source pixel that lands here is the one the descriptor samples.
			dx := float64(x - cx)
			dy := float64(y - cy)
			sx := cx + int(math.Round(cos*dx+sin*dy))
			sy := cy + int(math.Round(-sin*dx+cos*dy))
			if sx < 0 || sy < 0 || sx >= b.Dx() || sy >= b.Dy() {
				continue
			}
			dst.SetRGBA(x, y, src.RGBAAt(sx, sy))
		}
	}
	return dst
}

func TestBinaryDescriptorTransparentRegion(t *testing.T) {
	// Coverage weighting: RGB under a zero alpha is invisible. Two images that
	// differ only in the colour stored beneath full transparency must produce
	// the same (all-zero) descriptor, because every luminance is zero.
	cfg := DescriptorConfig{Bits: 32, PatchRadius: 3, Seed: 5}
	white := solid(9, 9, color.RGBA{255, 255, 255, 0})
	colour := solid(9, 9, color.RGBA{13, 200, 7, 0})
	a, err := BinaryDescriptor(white, Keypoint{X: 4, Y: 4}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	b, err := BinaryDescriptor(colour, Keypoint{X: 4, Y: 4}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	for i := range a {
		if a[i] != 0 || b[i] != 0 {
			t.Fatalf("transparent descriptor byte %d = %#02x/%#02x, want 0/0", i, a[i], b[i])
		}
	}
	// A half-transparent patch reads as dark on that side regardless of RGB.
	half := solid(9, 9, color.RGBA{255, 255, 255, 255})
	for y := 0; y < 9; y++ {
		for x := 4; x < 9; x++ {
			half.SetRGBA(x, y, color.RGBA{255, 255, 255, 0})
		}
	}
	got, err := BinaryDescriptor(half, Keypoint{X: 4, Y: 4}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	oracle := oracleBits(t, half, Keypoint{X: 4, Y: 4}, mustPattern(t, cfg))
	if string(got) != string(oracle) {
		t.Fatalf("half-transparent descriptor %x != oracle %x", got, oracle)
	}
	if allZero(got) {
		t.Fatal("opaque left side should beat the transparent right side in some pairs")
	}
}

func mustPattern(t *testing.T, cfg DescriptorConfig) []SamplePair {
	t.Helper()
	p, err := DescriptorPattern(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func allZero(b []byte) bool {
	for _, v := range b {
		if v != 0 {
			return false
		}
	}
	return true
}

func TestBinaryDescriptorDoesNotModifySource(t *testing.T) {
	src := grayOf(17, 15, func(x, y int) uint8 { return uint8((x*31 + y*7) % 256) })
	snapshot := append([]byte(nil), src.Pix...)
	cfg := DescriptorConfig{Bits: 64, PatchRadius: 5, Seed: 11}
	if _, err := BinaryDescriptor(src, Keypoint{X: 8, Y: 7, Angle: 30}, cfg); err != nil {
		t.Fatal(err)
	}
	if _, err := BinaryDescriptors(src, []Keypoint{{X: 8, Y: 7}, {X: 9, Y: 8}}, cfg); err != nil {
		t.Fatal(err)
	}
	for i := range snapshot {
		if snapshot[i] != src.Pix[i] {
			t.Fatalf("source mutated at byte %d: %d != %d", i, src.Pix[i], snapshot[i])
		}
	}
}

func TestBinaryDescriptorNonOriginImage(t *testing.T) {
	// Coordinates are relative to the image's own bounds: a keypoint given
	// relative to an image whose rect starts away from the origin describes the
	// same content as the same keypoint in the origin-anchored copy.
	src := image.NewRGBA(image.Rect(10, 20, 10+13, 20+13))
	for y := 0; y < 13; y++ {
		for x := 0; x < 13; x++ {
			v := uint8((x*53 + y*29) % 256)
			src.SetRGBA(10+x, 20+y, color.RGBA{v, v, v, 255})
		}
	}
	cfg := DescriptorConfig{Bits: 32, PatchRadius: 4, Seed: 3}
	kp := Keypoint{X: 6, Y: 6, Angle: 15}
	got, err := BinaryDescriptor(src, kp, cfg)
	if err != nil {
		t.Fatal(err)
	}
	want, err := BinaryDescriptor(ToRGBA(src), kp, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != string(want) {
		t.Fatalf("non-origin descriptor %x != origin copy %x", got, want)
	}
}

func TestBinaryDescriptorInvalidConfig(t *testing.T) {
	img := solid(16, 16, color.RGBA{0, 0, 0, 255})
	kp := Keypoint{X: 8, Y: 8}
	bad := []DescriptorConfig{
		{Bits: 0, PatchRadius: 4},
		{Bits: -8, PatchRadius: 4},
		{Bits: 7, PatchRadius: 4},   // not a whole number of bytes
		{Bits: 12, PatchRadius: 4},  // not a multiple of 8
		{Bits: 256, PatchRadius: 0}, // radius must be positive
		{Bits: 256, PatchRadius: -3},
		{Bits: 8, PatchRadius: int(^uint(0)>>1)/2 + 1}, // overflows the offset span
	}
	for _, cfg := range bad {
		if _, err := BinaryDescriptor(img, kp, cfg); err == nil {
			t.Errorf("BinaryDescriptor accepted invalid config %+v", cfg)
		}
		if _, err := DescriptorPattern(cfg); err == nil {
			t.Errorf("DescriptorPattern accepted invalid config %+v", cfg)
		}
		if _, err := BinaryDescriptors(img, []Keypoint{kp}, cfg); err == nil {
			t.Errorf("BinaryDescriptors accepted invalid config %+v", cfg)
		}
	}
	// Non-finite orientations cannot define a direction.
	for _, angle := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		if _, err := BinaryDescriptor(img, Keypoint{X: 8, Y: 8, Angle: angle}, DefaultDescriptorConfig()); err == nil {
			t.Errorf("accepted non-finite angle %g", angle)
		}
	}
	// An empty batch is valid and returns an empty, non-nil slice.
	got, err := BinaryDescriptors(img, nil, DefaultDescriptorConfig())
	if err != nil {
		t.Fatal(err)
	}
	if got == nil || len(got) != 0 {
		t.Fatalf("empty batch = %v, want empty non-nil slice", got)
	}
}

func TestBinaryDescriptorSampleOutOfBounds(t *testing.T) {
	// Default radius 15 needs a 31x31 patch; on a 16x16 image the centre
	// keypoint cannot be described at all.
	img := solid(16, 16, color.RGBA{100, 100, 100, 255})
	cfg := DefaultDescriptorConfig()
	_, err := BinaryDescriptor(img, Keypoint{X: 8, Y: 8}, cfg)
	if !errors.Is(err, ErrSampleOutOfBounds) {
		t.Fatalf("error = %v, want ErrSampleOutOfBounds", err)
	}
	// A keypoint outside the image is rejected even where a small radius might
	// otherwise land every sample inside it.
	small := DescriptorConfig{Bits: 8, PatchRadius: 1, Seed: 1}
	for _, kp := range []Keypoint{
		{X: -1, Y: 4},
		{X: 4, Y: -1},
		{X: 16, Y: 4},
		{X: 4, Y: 16},
	} {
		if _, err := BinaryDescriptor(img, kp, small); !errors.Is(err, ErrSampleOutOfBounds) {
			t.Errorf("keypoint %v: error = %v, want ErrSampleOutOfBounds", kp, err)
		}
	}
	// A keypoint inside the image whose patch reaches past the border is the
	// ordinary case: explicit error, no partial or padded descriptor.
	if _, err := BinaryDescriptor(img, Keypoint{X: 0, Y: 0}, small); !errors.Is(err, ErrSampleOutOfBounds) {
		t.Fatalf("corner keypoint: error = %v, want ErrSampleOutOfBounds", err)
	}
	// Just inside enough for the same radius: the patch still fits, so this
	// succeeds and is exactly one byte long.
	ok, err := BinaryDescriptor(img, Keypoint{X: 1, Y: 1}, small)
	if err != nil {
		t.Fatalf("interior keypoint: %v", err)
	}
	if len(ok) != 1 {
		t.Fatalf("descriptor length = %d, want 1", len(ok))
	}
	// The error names the offending keypoint of a batch.
	_, err = BinaryDescriptors(img, []Keypoint{{X: 8, Y: 8}, {X: 0, Y: 0}}, small)
	if !errors.Is(err, ErrSampleOutOfBounds) {
		t.Fatalf("batch error = %v, want ErrSampleOutOfBounds", err)
	}
	if !strings.Contains(err.Error(), "keypoint 1") {
		t.Fatalf("batch error %q does not name keypoint 1", err)
	}
	// An invalid keypoint in a batch is also attributed to its index.
	_, err = BinaryDescriptors(img, []Keypoint{{X: 8, Y: 8}, {X: 8, Y: 8, Angle: math.NaN()}}, small)
	if err == nil || !strings.Contains(err.Error(), "keypoint 1") {
		t.Fatalf("batch angle error = %v, want index 1", err)
	}
}

func TestBinaryDescriptorsBatchMatchesSingles(t *testing.T) {
	src := grayOf(41, 39, func(x, y int) uint8 { return uint8((x*17 + y*43 + x*y) % 256) })
	cfg := DescriptorConfig{Bits: 64, PatchRadius: 6, Seed: 21}
	kps := []Keypoint{
		{X: 10, Y: 10, Angle: 0},
		{X: 20, Y: 20, Angle: 90},
		{X: 30, Y: 12, Angle: 33.5},
		{X: 22, Y: 28, Angle: -170},
	}
	batch, err := BinaryDescriptors(src, kps, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(batch) != len(kps) {
		t.Fatalf("batch returned %d descriptors, want %d", len(batch), len(kps))
	}
	for i, kp := range kps {
		single, err := BinaryDescriptor(src, kp, cfg)
		if err != nil {
			t.Fatal(err)
		}
		if string(batch[i]) != string(single) {
			t.Fatalf("batch[%d] = %x, single = %x", i, batch[i], single)
		}
		if len(batch[i]) != cfg.Bits/8 {
			t.Fatalf("batch[%d] length = %d, want %d", i, len(batch[i]), cfg.Bits/8)
		}
	}
}

func TestHammingDistance(t *testing.T) {
	cases := []struct {
		name string
		a, b []byte
		want int
	}{
		{"identical", []byte{0x00, 0xFF, 0x5A}, []byte{0x00, 0xFF, 0x5A}, 0},
		{"single bit", []byte{0x00}, []byte{0x08}, 1},
		{"all bits of a byte", []byte{0x00}, []byte{0xFF}, 8},
		{"across bytes", []byte{0x0F, 0xF0}, []byte{0xF0, 0x0F}, 16},
		{"mixed", []byte{0xAA, 0x55, 0x01}, []byte{0x55, 0xAA, 0x80}, 8 + 8 + 2},
		{"empty", []byte{}, nil, 0},
	}
	for _, c := range cases {
		got, err := HammingDistance(c.a, c.b)
		if err != nil {
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		if got != c.want {
			t.Errorf("%s: HammingDistance = %d, want %d", c.name, got, c.want)
		}
		rev, err := HammingDistance(c.b, c.a)
		if err != nil || rev != got {
			t.Errorf("%s: not symmetric: %d vs %d (%v)", c.name, rev, got, err)
		}
	}
	if _, err := HammingDistance([]byte{1}, []byte{1, 2}); err == nil {
		t.Fatal("expected an error for differing lengths")
	}
}
