from manim import *
import numpy as np


class FourierPortraitWithZoom(Scene):
    def construct(self):
        svg = SVGMobject("portrait.svg")
        main_path = max(svg.family_members_with_points(), key=lambda m: m.get_arc_length())
        main_path.set_height(6.2).move_to(RIGHT * 2.5)

        # Sample N = 8192 points along the single continuous TSP stipple loop
        N = 8192
        samples = np.array([
            main_path.point_from_proportion(alpha)
            for alpha in np.linspace(0, 1, N, endpoint=False)
        ])
        complex_points = samples[:, 0] + 1j * samples[:, 1]

        # Compute Fourier coefficients & sort largest to smallest
        coeffs = np.fft.fft(complex_points) / N
        freqs = np.fft.fftfreq(N, d=1.0 / N)
        order = np.argsort(np.abs(coeffs))[::-1]
        coeffs, freqs = coeffs[order], freqs[order]

        t_tracker = ValueTracker(0.0)

        def evaluate_chain(scale_factor=1.0, offset=np.zeros(3)):
            t = t_tracker.get_value()
            vecs = coeffs * np.exp(1j * TAU * freqs * t)
            cumulative = np.cumsum(vecs)
            starts_c = np.concatenate(([0j], cumulative[:-1]))
            starts = np.column_stack((starts_c.real, starts_c.imag, np.zeros(N))) * scale_factor + offset
            ends = np.column_stack((cumulative.real, cumulative.imag, np.zeros(N))) * scale_factor + offset
            radii = np.abs(coeffs) * scale_factor
            return starts, ends, radii

        def build_vectors(scale_factor=1.0, offset=np.zeros(3), min_r=0.004):
            starts, ends, radii = evaluate_chain(scale_factor=scale_factor, offset=offset)
            group = VGroup()
            for start, end, r in zip(starts, ends, radii):
                if r > min_r:
                    circle = Circle(radius=r, color=GREY_C, stroke_width=0.8, stroke_opacity=0.35)
                    circle.move_to(start)
                    vec = Line(start, end, color=WHITE, stroke_width=1.2)
                    if r > 0.15:
                        vec.add_tip(tip_length=0.12, tip_width=0.1)
                    group.add(circle, vec)
            return group

        def current_tip():
            _, ends, _ = evaluate_chain(scale_factor=1.0)
            return ends[-1]

        epicycles = always_redraw(lambda: build_vectors(scale_factor=1.0, min_r=0.004))
        traced_path = TracedPath(
            current_tip,
            stroke_color=YELLOW_B,
            stroke_width=2.2,
        )

        # Top-left Zoom Inset Box (6x magnification centered on the drawing tip)
        zoom_factor = 6.0
        box_center = LEFT * 3.8 + UP * 1.6
        inset_frame = Rectangle(width=5.2, height=3.4, color=BLUE_B, stroke_width=1.5).move_to(box_center)
        inset_bg = Rectangle(width=5.2, height=3.4, fill_color=BLACK, fill_opacity=1, stroke_width=0).move_to(box_center)

        def get_zoomed_epicycles():
            tip = current_tip()
            shift = box_center - tip * zoom_factor
            return build_vectors(scale_factor=zoom_factor, offset=shift, min_r=0.01)

        zoomed_epicycles = always_redraw(get_zoomed_epicycles)

        tracker_box = always_redraw(
            lambda: Rectangle(
                width=5.2 / zoom_factor,
                height=3.4 / zoom_factor,
                color=BLUE_B,
                stroke_width=1,
            ).move_to(current_tip())
        )

        self.add(epicycles, traced_path, tracker_box, inset_bg, zoomed_epicycles, inset_frame)
        self.play(t_tracker.animate.set_value(1.0), run_time=15, rate_func=linear)
        self.wait(1)
