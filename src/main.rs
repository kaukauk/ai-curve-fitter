use eframe::{egui, NativeOptions};
use egui::{CentralPanel, Slider, TopBottomPanel, TextStyle};

struct MyApp {
    points: Vec<(f64, f64)>,
    coeffs: Vec<f64>,
}

impl MyApp {
    fn new(points: Vec<(f64, f64)>, coeffs: Vec<f64>) -> Self {
        Self { points, coeffs }
    }
}

impl eframe::App for MyApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        TopBottomPanel::top("controls").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label("Coefficients:");
                if ui.button("+").clicked() && self.coeffs.len() < 5 {
                    self.coeffs.push(0.0);
                }
                if ui.button("-").clicked() && self.coeffs.len() > 1 {
                    self.coeffs.pop();
                }
            });

            let mut polynomial_str = String::from("y = ");
            for (i, coeff) in self.coeffs.iter().enumerate().rev() {
                if i < self.coeffs.len() - 1 {
                    polynomial_str.push_str(" + ");
                }
                polynomial_str.push_str(&format!("{:.2}x^{}", coeff, i));
            }
            ui.label(polynomial_str);

            ui.horizontal(|ui| {
                for (i, coeff) in self.coeffs.iter_mut().enumerate() {
                    ui.add(Slider::new(coeff, -10.0..=10.0).text(format!("c{}", i)));
                }
            });
        });

        CentralPanel::default().show(ctx, |ui| {
            let painter = ui.painter();
            let rect = ui.max_rect();

            let to_screen = |(x, y): (f64, f64)| -> egui::Pos2 {
                let x = rect.left() + (x as f32 + 3.0) / 6.0 * rect.width();
                let y = rect.bottom() - (y as f32 / 6.0 * rect.height());
                egui::pos2(x, y)
            };

            // Draw points
            for &(x, y) in &self.points {
                let pos = to_screen((x, y));
                painter.circle_filled(pos, 3.0, egui::Color32::RED);
            }

            // Draw curve
            let mut last_pos = None;
            for x in (-300..=300).map(|x| x as f64 / 100.0) {
                let y = self.coeffs.iter().enumerate().fold(0.0, |acc, (i, &c)| acc + c * x.powi(i as i32));
                let pos = to_screen((x, y));
                if let Some(last_pos) = last_pos {
                    painter.line_segment([last_pos, pos], (1.0, egui::Color32::BLUE));
                }
                last_pos = Some(pos);
            }

            // Calculate and display squared error
            let squared_error: f64 = self.points.iter().map(|&(px, py)| {
                let curve_y = self.coeffs.iter().enumerate().fold(0.0, |acc, (i, &c)| acc + c * px.powi(i as i32));
                (py - curve_y).powi(2)
            }).sum();

            let error_text = format!("Sq. Error: {:.2}", squared_error);
            let text_pos = egui::pos2(rect.right() - 100.0, rect.bottom() - 20.0);
            let font_id = TextStyle::Body.resolve(ui.style());
            painter.text(text_pos, egui::Align2::RIGHT_BOTTOM, error_text, font_id, egui::Color32::BLACK);
        });
    }
}

fn main() {
    let points = vec![
        (-2.0, 4.6), (-1.8, 3.9), (-1.6, 3.8), (-1.4, 3.1), (-1.2, 3.3),
        (-1.0, 2.6), (-0.8, 2.3), (-0.6, 2.0), (-0.4, 1.9), (-0.2, 1.8),
        (0.0, 2.0), (0.2, 2.5), (0.4, 2.7), (0.6, 3.0), (0.8, 3.1),
        (1.0, 3.5), (1.2, 3.8), (1.4, 4.1), (1.6, 4.4), (1.8, 4.8),
    ];
    let coeffs = vec![2.0, 0.0, 0.6]; // c0, c1, c2 for 0.6x^2 + 0x + 2

    let options = NativeOptions::default();
    eframe::run_native(
        "Curve Fitter",
        options,
        Box::new(|_cc| Box::new(MyApp::new(points, coeffs))),
    )
    .unwrap();
}
