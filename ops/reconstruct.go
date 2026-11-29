package ops

import (
	"fmt"
	"image"

	"github.com/go-gfx/gfx/raster"

	"github.com/go-images/images/internal/kernels"
)

// Connectivity selects the adjacency used by a flood-style operation: which
// neighbours of a pixel count as connected to it.
type Connectivity int

const (
	// Connect4 is four-connectivity: only the axis-aligned neighbours (up,
	// down, left, right) are connected.
	Connect4 Connectivity = 4
	// Connect8 is eight-connectivity: the four axis-aligned neighbours plus
	// the four diagonals are connected.
	Connect8 Connectivity = 8
)

// String names the adjacency for diagnostics and benchmark subtests; an
// invalid value reports its integer form.
func (c Connectivity) String() string {
	switch c {
	case Connect4:
		return "Connect4"
	case Connect8:
		return "Connect8"
	default:
		return fmt.Sprintf("Connectivity(%d)", int(c))
	}
}

// Reconstruct returns the grayscale morphological reconstruction by dilation
// of marker under mask, i.e. the geodesic dilation of marker repeated until it
// reaches a fixed point, with every step constrained by mask. Starting from
// the marker pixels, intensity spreads through the connected region over the
// given adjacency (Connect4 or Connect8); each output pixel is raised to the
// largest marker-derived value that can reach it without ever exceeding the
// mask value at that pixel. Pixels whose mask value cannot be reached from a
// marker keep their (clipped) marker value — in the usual zero-marker case,
// zero. This is the operator that restores a thin corridor erased by an
// ordinary Open/Close from a small seed, while disconnected islands stay
// untouched.
//
// The result is deterministic and independent of pixel ordering: the flood
// runs to idempotence with no fixed iteration budget, so an arbitrarily long
// winding corridor is never truncated, and only O(width*height) scratch is
// retained — the working image plus fixed-size index arrays, never a frame
// per iteration. The three colour channels are reconstructed independently;
// alpha is taken from mask, matching the Erode/Dilate convention.
//
// Marker and mask must have equal bounds; otherwise an error is returned.
// Marker pixels above the corresponding mask pixel are clipped to the mask
// rather than rejected, so the precondition marker <= mask always holds on
// entry. A marker or mask with empty bounds yields an empty image. An image
// with transparent pixels is processed like any other: its RGB bytes still
// spread under their RGB mask, and the mask's alpha passes through unchanged.
// Connectivity must be Connect4 or Connect8; any other value is an error.
func Reconstruct(marker, mask image.Image, conn Connectivity) (*image.RGBA, error) {
	if conn != Connect4 && conn != Connect8 {
		return nil, fmt.Errorf("images: morphology: connectivity must be Connect4 or Connect8, got %d", conn)
	}
	mr := ToRGBA(marker)
	ms := ToRGBA(mask)
	mb, sb := mr.Bounds(), ms.Bounds()
	if mb.Dx() != sb.Dx() || mb.Dy() != sb.Dy() {
		return nil, fmt.Errorf("images: morphology: marker and mask bounds differ: marker %v, mask %v", mb, sb)
	}
	dst := newLike(ms)
	if sb.Empty() {
		return dst, nil
	}
	kernels.ReconstructDilate(dst.Pix, mr.Pix, ms.Pix, sb.Dx(), sb.Dy(), conn == Connect8)
	return dst, nil
}

// ReconstructRaster is the raster-typed façade for Reconstruct; it propagates
// Reconstruct's error for mismatched bounds or an invalid connectivity.
func ReconstructRaster(marker, mask *raster.Image, conn Connectivity) (*raster.Image, error) {
	out, err := Reconstruct(AsRGBA(marker), AsRGBA(mask), conn)
	if err != nil {
		return nil, err
	}
	return AsRaster(out), nil
}
