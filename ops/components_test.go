// Copyright (c) 2026, the go-images authors
// All rights reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

package ops

import (
	"errors"
	"image"
	"image/color"
	"math/rand"
	"reflect"
	"sort"
	"testing"
)

// floodComponents is the oracle: a plain stack-based flood fill, no runs, no
// union-find.
func floodComponents(m *image.Gray, conn int) []Component {
	b := m.Bounds()
	w, h := b.Dx(), b.Dy()
	seen := make([]bool, w*h)
	var out []Component
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if seen[y*w+x] || m.Pix[y*m.Stride+x] == 0 {
				continue
			}
			c := Component{Bounds: image.Rect(x, y, x+1, y+1), Seed: image.Pt(x, y).Add(b.Min)}
			stack := [][2]int{{x, y}}
			seen[y*w+x] = true
			for len(stack) > 0 {
				p := stack[len(stack)-1]
				stack = stack[:len(stack)-1]
				c.Area++
				c.Bounds = c.Bounds.Union(image.Rect(p[0], p[1], p[0]+1, p[1]+1))
				for dy := -1; dy <= 1; dy++ {
					for dx := -1; dx <= 1; dx++ {
						if (dx == 0 && dy == 0) || (conn == 4 && dx != 0 && dy != 0) {
							continue
						}
						nx, ny := p[0]+dx, p[1]+dy
						if nx < 0 || ny < 0 || nx >= w || ny >= h || seen[ny*w+nx] || m.Pix[ny*m.Stride+nx] == 0 {
							continue
						}
						seen[ny*w+nx] = true
						stack = append(stack, [2]int{nx, ny})
					}
				}
			}
			c.Bounds = c.Bounds.Add(b.Min)
			out = append(out, c)
		}
	}
	return out
}

func randMask(r *rand.Rand, w, h int, density float64) *image.Gray {
	m := image.NewGray(image.Rect(r.Intn(5)-2, r.Intn(5)-2, 0, 0))
	m.Rect.Max = m.Rect.Min.Add(image.Pt(w, h))
	m.Stride = w + r.Intn(3)
	m.Pix = make([]uint8, m.Stride*h)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if r.Float64() < density {
				m.Pix[y*m.Stride+x] = uint8(1 + r.Intn(255))
			}
		}
	}
	return m
}

func canon(c []Component) []Component {
	c = append([]Component(nil), c...)
	sort.Slice(c, func(i, j int) bool {
		a, b := c[i].Bounds, c[j].Bounds
		if a.Min.Y != b.Min.Y {
			return a.Min.Y < b.Min.Y
		}
		if a.Min.X != b.Min.X {
			return a.Min.X < b.Min.X
		}
		return c[i].Area < c[j].Area
	})
	return c
}

func TestComponentsMatchFloodFill(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 400; i++ {
		w, h := 1+r.Intn(40), 1+r.Intn(40)
		m := randMask(r, w, h, []float64{0.1, 0.3, 0.5, 0.7}[i%4])
		for _, conn := range []int{4, 8} {
			got, err := ConnectedComponents(m, ComponentOptions{Connectivity: conn})
			if err != nil {
				t.Fatal(err)
			}
			want := floodComponents(m, conn)
			if !reflect.DeepEqual(canon(got), canon(want)) {
				t.Fatalf("case %d conn %d %dx%d: got %v want %v", i, conn, w, h, got, want)
			}
		}
	}
}

// The corner of a component's box need not be one of its pixels: here the box
// of the L starts at (10,20) but its first pixel is (11,20), and another
// component sits inside the box. Seed names the right one.
func TestComponentsSeedIsAPixelOfTheComponent(t *testing.T) {
	m := image.NewGray(image.Rect(10, 20, 15, 25))
	for _, p := range []image.Point{{11, 20}, {11, 21}, {10, 21}, {11, 22}, {13, 22}} {
		m.SetGray(p.X, p.Y, color.Gray{255})
	}
	// (11,20),(11,21),(10,21),(11,22) are one 4-connected L; (13,22) is alone.
	c, err := ConnectedComponents(m, ComponentOptions{Connectivity: 4})
	if err != nil || len(c) != 2 {
		t.Fatalf("got %v %v", c, err)
	}
	if c[0].Seed != image.Pt(11, 20) || c[0].Bounds.Min != image.Pt(10, 20) {
		t.Errorf("L: seed %v bounds %v", c[0].Seed, c[0].Bounds)
	}
	if m.GrayAt(c[0].Bounds.Min.X, c[0].Bounds.Min.Y).Y != 0 {
		t.Fatal("test premise: box corner must be background")
	}
	if c[1].Seed != image.Pt(13, 22) {
		t.Errorf("dot: seed %v", c[1].Seed)
	}
}

func TestComponentsRefuseNilAndHugeSide(t *testing.T) {
	if _, err := ConnectedComponents(nil, ComponentOptions{}); !errors.Is(err, ErrComponentOptions) {
		t.Errorf("nil image: %v", err)
	}
	// Zero rows, so the pixel product is 0 and only the side bound can refuse.
	wide := &image.Gray{Rect: image.Rect(0, 0, 1<<30+1, 0)}
	if _, err := ConnectedComponents(wide, ComponentOptions{}); !errors.Is(err, ErrComponentLimit) {
		t.Errorf("wide image: %v", err)
	}
	tall := &image.Gray{Rect: image.Rect(0, 0, 0, 1<<30+1)}
	if _, err := ConnectedComponents(tall, ComponentOptions{}); !errors.Is(err, ErrComponentLimit) {
		t.Errorf("tall image: %v", err)
	}
}

func TestComponentsDiagonal(t *testing.T) {
	m := image.NewGray(image.Rect(0, 0, 3, 3))
	m.Pix[0], m.Pix[4], m.Pix[8] = 255, 255, 255
	c8, _ := ConnectedComponents(m, ComponentOptions{})
	c4, _ := ConnectedComponents(m, ComponentOptions{Connectivity: 4})
	if len(c8) != 1 || c8[0].Area != 3 {
		t.Errorf("8-connected diagonal: %v", c8)
	}
	if len(c4) != 3 {
		t.Errorf("4-connected diagonal: %v", c4)
	}
}

func TestComponentsEmptyAndBlank(t *testing.T) {
	for _, m := range []*image.Gray{image.NewGray(image.Rect(0, 0, 0, 0)), image.NewGray(image.Rect(0, 0, 9, 9))} {
		c, err := ConnectedComponents(m, ComponentOptions{})
		if err != nil || len(c) != 0 {
			t.Errorf("got %v %v", c, err)
		}
	}
}

func TestComponentsLimits(t *testing.T) {
	m := image.NewGray(image.Rect(0, 0, 100, 100))
	if _, err := ConnectedComponents(m, ComponentOptions{MaxPixels: 9999}); !errors.Is(err, ErrComponentLimit) {
		t.Errorf("pixels: %v", err)
	}
	// A checkerboard is the worst case: one run per two pixels.
	for y := 0; y < 100; y++ {
		for x := 0; x < 100; x++ {
			if (x+y)%2 == 0 {
				m.Pix[y*m.Stride+x] = 255
			}
		}
	}
	if _, err := ConnectedComponents(m, ComponentOptions{MaxRuns: 100}); !errors.Is(err, ErrComponentLimit) {
		t.Errorf("runs: %v", err)
	}
	if _, err := ConnectedComponents(m, ComponentOptions{Connectivity: 4, MaxComponents: 10}); !errors.Is(err, ErrComponentLimit) {
		t.Errorf("components: %v", err)
	}
	for _, o := range []ComponentOptions{{Connectivity: 6}, {MaxPixels: -1}, {MaxRuns: -1}, {MaxComponents: -1}} {
		if _, err := ConnectedComponents(m, o); !errors.Is(err, ErrComponentOptions) {
			t.Errorf("%+v: %v", o, err)
		}
	}
	// A width beyond int32 coordinates is refused even when MaxPixels allows
	// it; the check precedes any read of Pix, so no memory is needed.
	wide := &image.Gray{Rect: image.Rect(0, 0, 1<<30+1, 1)}
	if _, err := ConnectedComponents(wide, ComponentOptions{MaxPixels: 1 << 40}); !errors.Is(err, ErrComponentLimit) {
		t.Errorf("wide: %v", err)
	}
	if _, err := ConnectedComponents(nil, ComponentOptions{}); !errors.Is(err, ErrComponentOptions) {
		t.Errorf("nil: %v", err)
	}
}

func FuzzConnectedComponents(f *testing.F) {
	f.Add(uint8(5), uint8(5), []byte{1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1})
	f.Add(uint8(1), uint8(1), []byte{255})
	f.Add(uint8(0), uint8(7), []byte{})
	f.Fuzz(func(t *testing.T, w, h uint8, pix []byte) {
		m := image.NewGray(image.Rect(0, 0, int(w), int(h)))
		copy(m.Pix, pix)
		for _, conn := range []int{4, 8} {
			got, err := ConnectedComponents(m, ComponentOptions{Connectivity: conn})
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(canon(got), canon(floodComponents(m, conn))) {
				t.Fatalf("conn %d: disagrees with flood fill", conn)
			}
		}
	})
}
