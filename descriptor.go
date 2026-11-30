package images

import (
	"errors"
	"fmt"
	"image"
	"math"
	"math/bits"
)

// Keypoint is a feature location together with the direction the local
// descriptor should be sampled in. X and Y are integer pixel coordinates
// relative to the top-left of img's bounds (the same coordinate system every
// other operation exposes), and Angle is an orientation in degrees.
//
// Angle follows the rotation convention of Rotation and Rotate: an offset
// (dx, dy) from the keypoint is mapped to
//
//	(cos(a)*dx - sin(a)*dy, sin(a)*dx + cos(a)*dy)
//
// with a = Angle*pi/180. Because image rows grow downwards, a positive angle
// turns clockwise on screen; 90, 180 and 270 degrees are exact quarter turns.
type Keypoint struct {
	X, Y  int
	Angle float64
}

// DescriptorConfig selects the fixed sampling pattern of a binary descriptor
// and the length of the result.
//
// The sampling pattern depends only on Seed, PatchRadius and Bits: the same
// configuration always produces the same bit length, the same bit order and
// the same descriptor bytes for the same image content, on every run and every
// architecture. Raising Bits keeps the existing bits as a prefix and appends
// new tests, so a short descriptor can be widened without invalidating the
// comparisons already made.
type DescriptorConfig struct {
	// Bits is the number of intensity comparisons (one per bit). It must be
	// positive and a multiple of 8, so the descriptor is exactly Bits/8 bytes
	// and its bit length is unambiguous.
	Bits int
	// PatchRadius bounds every sample offset to [-PatchRadius, PatchRadius] on
	// each axis: the sampled pixels lie in the (2*PatchRadius+1)-square patch
	// centred on the keypoint. It must be positive.
	PatchRadius int
	// Seed selects the sampling pattern. Any value is valid; two descriptors
	// are comparable only when they were built with the same Seed,
	// PatchRadius and Bits.
	Seed uint64
}

// DefaultDescriptorConfig returns the conventional configuration: 256 bits
// (32 bytes) sampled from a 31x31 patch.
func DefaultDescriptorConfig() DescriptorConfig {
	return DescriptorConfig{Bits: 256, PatchRadius: 15, Seed: 0x9E3779B97F4A7C15}
}

// SamplePair is one comparison of a binary descriptor: bit i is set when the
// image is brighter at A than at B. Both are integer offsets from the keypoint,
// before the keypoint's Angle is applied.
type SamplePair struct {
	A, B image.Point
}

// ErrSampleOutOfBounds reports that a keypoint is so close to the image border
// that one of its samples falls outside the image. The descriptor is not
// computed; callers that want border keypoints must move them inwards or use a
// smaller PatchRadius.
var ErrSampleOutOfBounds = errors.New("images: binary descriptor: sample outside image bounds")

// splitmix64 is the reference SplitMix64 generator: a small, fully specified
// PRNG whose output stream depends only on the seed. Reproducibility hinges on
// it being fixed here rather than on math/rand's package-level state.
func splitmix64(state *uint64) uint64 {
	*state += 0x9E3779B97F4A7C15
	z := *state
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

// validate checks the configuration fields that every descriptor entry point
// shares.
func (cfg DescriptorConfig) validate() error {
	if cfg.Bits <= 0 || cfg.Bits%8 != 0 {
		return fmt.Errorf("images: binary descriptor: bits must be a positive multiple of 8, got %d", cfg.Bits)
	}
	if cfg.PatchRadius <= 0 {
		return fmt.Errorf("images: binary descriptor: patch radius must be positive, got %d", cfg.PatchRadius)
	}
	// 2*PatchRadius+1 must not overflow int (the span the pattern generator
	// reduces into), and the offsets must stay representable next to a
	// keypoint coordinate. Halving the maximum keeps both operations safe.
	if cfg.PatchRadius > (int(^uint(0)>>1)-1)/2 {
		return fmt.Errorf("images: binary descriptor: patch radius too large: %d", cfg.PatchRadius)
	}
	return nil
}

// DescriptorPattern returns the deterministic sequence of sample pairs a
// descriptor with this configuration compares. Bit i of the descriptor is the
// comparison of pair i; the pattern for Bits=N is a prefix of the pattern for
// any larger Bits under the same Seed and PatchRadius.
//
// Coordinates are generated with SplitMix64 seeded by cfg.Seed: each offset
// component is v mod (2*PatchRadius+1) - PatchRadius for successive 64-bit
// outputs v, and a pair whose two points coincide is redrawn. The generator is
// specified here rather than taken from math/rand so the bit sequence is stable
// across Go releases and architectures.
//
// It returns an error under the same invalid configurations as BinaryDescriptor.
func DescriptorPattern(cfg DescriptorConfig) ([]SamplePair, error) {
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	span := uint64(2*cfg.PatchRadius + 1)
	state := cfg.Seed
	next := func() int {
		return int(splitmix64(&state)%span) - cfg.PatchRadius
	}
	pairs := make([]SamplePair, cfg.Bits)
	for i := range pairs {
		a := image.Point{X: next(), Y: next()}
		b := image.Point{X: next(), Y: next()}
		for a == b {
			b = image.Point{X: next(), Y: next()}
		}
		pairs[i] = SamplePair{A: a, B: b}
	}
	return pairs, nil
}

// BinaryDescriptor returns the cfg.Bits/8-byte binary descriptor of the patch
// around kp in img: a BRIEF-style set of intensity comparisons at the fixed
// sample pairs from DescriptorPattern, rotated by kp.Angle.
//
// Bit i is set (1) when the luminance at pair i's point A is strictly greater
// than at point B, and clear (0) otherwise (ties compare as 0). Bits are packed
// least-significant-bit first: bit i is mask 1<<(i%8) of byte i/8. The result
// therefore has exactly cfg.Bits bits, in the pattern order documented by
// DescriptorPattern.
//
// Luminance is the Rec. 601 weighted sum 0.299*R + 0.587*G + 0.114*B, scaled
// by alpha/255. Premultiplying by coverage makes a fully transparent pixel read
// as zero intensity (so a cut-out region is uniformly dark and cannot create a
// spurious comparison), while an opaque image reduces to the ordinary
// luminance. The stored RGB of a transparent pixel is never consulted on its
// own and img is never modified.
//
// A sample is taken at the nearest pixel to the rotated offset, rounding
// half away from zero. If any sample (or the keypoint itself) falls outside
// img's bounds the descriptor is not computed and the error wraps
// ErrSampleOutOfBounds; samples are never clamped, so a border keypoint cannot
// silently return a descriptor of the wrong content. It also returns an error
// if cfg is invalid or kp.Angle is NaN or infinite.
func BinaryDescriptor(img image.Image, kp Keypoint, cfg DescriptorConfig) ([]byte, error) {
	pairs, err := DescriptorPattern(cfg)
	if err != nil {
		return nil, err
	}
	if err := validateKeypoint(kp); err != nil {
		return nil, err
	}
	src := ToRGBA(img)
	dst := make([]byte, cfg.Bits/8)
	if err := describe(src, kp, pairs, dst); err != nil {
		return nil, err
	}
	return dst, nil
}

// BinaryDescriptors returns the descriptors of every keypoint in kps, using one
// sampling pattern and one conversion of img for the whole batch. Each element
// is identical to the result of calling BinaryDescriptor for that keypoint.
// An empty kps yields an empty, non-nil slice. If a keypoint is invalid or out
// of bounds the error names its index.
func BinaryDescriptors(img image.Image, kps []Keypoint, cfg DescriptorConfig) ([][]byte, error) {
	pairs, err := DescriptorPattern(cfg)
	if err != nil {
		return nil, err
	}
	for i := range kps {
		if err := validateKeypoint(kps[i]); err != nil {
			return nil, fmt.Errorf("images: binary descriptors: keypoint %d: %w", i, err)
		}
	}
	src := ToRGBA(img)
	out := make([][]byte, len(kps))
	for i, kp := range kps {
		out[i] = make([]byte, cfg.Bits/8)
		if err := describe(src, kp, pairs, out[i]); err != nil {
			return nil, fmt.Errorf("images: binary descriptors: keypoint %d: %w", i, err)
		}
	}
	return out, nil
}

// HammingDistance returns the number of differing bits between two equally
// long binary descriptors (the number of bytes need not be a descriptor length,
// but the two slices must have the same length; two empty descriptors have
// distance zero). It is the natural distance for matching descriptors produced
// by BinaryDescriptor.
func HammingDistance(a, b []byte) (int, error) {
	if len(a) != len(b) {
		return 0, fmt.Errorf("images: hamming distance: descriptor lengths differ: %d and %d bytes", len(a), len(b))
	}
	d := 0
	for i := range a {
		d += bits.OnesCount8(a[i] ^ b[i])
	}
	return d, nil
}

// validateKeypoint rejects non-finite orientations. Coordinates are checked
// per sample, where the actual patch extent is known.
func validateKeypoint(kp Keypoint) error {
	if math.IsNaN(kp.Angle) || math.IsInf(kp.Angle, 0) {
		return fmt.Errorf("images: keypoint (%d,%d): angle must be finite, got %g", kp.X, kp.Y, kp.Angle)
	}
	return nil
}

// describe fills dst with the bits of kp's descriptor. src must be an
// origin-anchored RGBA image and len(dst)*8 must equal len(pairs).
func describe(src *image.RGBA, kp Keypoint, pairs []SamplePair, dst []byte) error {
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	// A keypoint outside the image describes nothing: reject it explicitly
	// rather than letting a one-sided pattern happen to land on real pixels.
	if kp.X < 0 || kp.Y < 0 || kp.X >= w || kp.Y >= h {
		return fmt.Errorf("%w: keypoint (%d,%d) outside a %dx%d image",
			ErrSampleOutOfBounds, kp.X, kp.Y, w, h)
	}
	theta := kp.Angle * math.Pi / 180
	sin, cos := math.Sincos(theta)
	for i, pair := range pairs {
		ax, ay := rotateOffset(pair.A, cos, sin)
		bx, by := rotateOffset(pair.B, cos, sin)
		la, err := sampleLuma(src, kp.X, kp.Y, ax, ay, w, h)
		if err != nil {
			return err
		}
		lb, err := sampleLuma(src, kp.X, kp.Y, bx, by, w, h)
		if err != nil {
			return err
		}
		if la > lb {
			dst[i>>3] |= 1 << uint(i&7)
		}
	}
	return nil
}

// rotateOffset applies the package's rotation convention to an integer sample
// offset.
func rotateOffset(p image.Point, cos, sin float64) (float64, float64) {
	x, y := float64(p.X), float64(p.Y)
	return cos*x - sin*y, sin*x + cos*y
}

// sampleLuma returns the coverage-weighted luminance at the pixel nearest to
// (kp.X+dx, kp.Y+dy), or ErrSampleOutOfBounds when that pixel is outside the
// w by h image. Rounding half away from zero matches math.Round.
func sampleLuma(src *image.RGBA, kx, ky int, dx, dy float64, w, h int) (float64, error) {
	x := int64(kx) + int64(math.Round(dx))
	y := int64(ky) + int64(math.Round(dy))
	if x < 0 || y < 0 || x >= int64(w) || y >= int64(h) {
		return 0, fmt.Errorf("%w: keypoint (%d,%d) sampled (%d,%d) of a %dx%d image",
			ErrSampleOutOfBounds, kx, ky, x, y, w, h)
	}
	i := src.PixOffset(int(x), int(y))
	a := float64(src.Pix[i+3]) / 255
	return a * (0.299*float64(src.Pix[i]) + 0.587*float64(src.Pix[i+1]) + 0.114*float64(src.Pix[i+2])), nil
}
