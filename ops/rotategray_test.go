// Copyright (c) 2026, the go-images authors
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

package ops

import (
	"image"
	"math/rand"
	"testing"
)

func randGray(r *rand.Rand, w, h int) *image.Gray {
	g := image.NewGray(image.Rect(0, 0, w, h))
	for i := range g.Pix {
		g.Pix[i] = uint8(r.Intn(256))
	}
	return g
}

// With fill 0 RotateGray is channel 0 of Rotate, byte for byte.
func TestRotateGrayMatchesRotate(t *testing.T) {
	r := rand.New(rand.NewSource(7))
	for i, angle := range []float64{0, 0.4, -1.7, 5, -12.5, 33, 90, -180} {
		g := randGray(r, 17+i, 23+2*i)
		want := Rotate(g, angle, false)
		got := RotateGray(g, angle, 0)
		if got.Bounds() != g.Bounds() {
			t.Fatalf("angle %g: bounds %v", angle, got.Bounds())
		}
		for y := 0; y < g.Rect.Dy(); y++ {
			for x := 0; x < g.Rect.Dx(); x++ {
				if a, b := got.Pix[y*got.Stride+x], want.Pix[want.PixOffset(x, y)]; a != b {
					t.Fatalf("angle %g at (%d,%d): got %d want %d", angle, x, y, a, b)
				}
			}
		}
	}
}

// A white fill is the inverse of turning the inverted image with fill 0 (to
// within the rounding of a half), and the corners come back as the fill.
func TestRotateGrayFill(t *testing.T) {
	r := rand.New(rand.NewSource(8))
	g := randGray(r, 40, 30)
	inv := image.NewGray(g.Rect)
	for i, v := range g.Pix {
		inv.Pix[i] = 255 - v
	}
	rot := Rotate(inv, 10, false)
	got := RotateGray(g, 10, 255)
	for y := 0; y < 30; y++ {
		for x := 0; x < 40; x++ {
			a, b := int(got.Pix[y*got.Stride+x]), 255-int(rot.Pix[rot.PixOffset(x, y)])
			if d := a - b; d < -1 || d > 1 {
				t.Fatalf("(%d,%d): got %d want %d", x, y, a, b)
			}
		}
	}
	if got.Pix[0] != 255 || got.Pix[got.Stride*29+39] != 255 {
		t.Errorf("corners %d %d, want the fill 255", got.Pix[0], got.Pix[got.Stride*29+39])
	}
}

func TestRotateGrayOffsetAndEmpty(t *testing.T) {
	g := randGray(rand.New(rand.NewSource(9)), 12, 9)
	shifted := image.NewGray(image.Rect(5, -3, 17, 6))
	copy(shifted.Pix, g.Pix)
	a, b := RotateGray(g, 7, 200), RotateGray(shifted, 7, 200)
	if string(a.Pix) != string(b.Pix) || b.Rect.Min != (image.Point{}) {
		t.Error("a sub-image must turn like the same pixels at the origin, anchored at 0,0")
	}
	if e := RotateGray(image.NewGray(image.Rect(0, 0, 0, 5)), 3, 0); !e.Bounds().Empty() {
		t.Errorf("empty: %v", e.Bounds())
	}
}
