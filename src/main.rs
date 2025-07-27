use std::sync::mpsc;
use std::thread;
use eframe::{egui, NativeOptions};
use egui::{CentralPanel, Slider, TopBottomPanel, TextStyle};
use std::sync::{Arc, Mutex};
use actix_web::{web, App, HttpResponse, HttpServer};
use serde::Deserialize;

#[derive(Deserialize)]
struct CoeffsUpdate {
    coeffs: Vec<f64>,
}

async fn update_coeffs(
    coeffs: web::Data<Arc<Mutex<Vec<f64>>>>,
    update: web::Json<CoeffsUpdate>,
    repaint_tx: web::Data<mpsc::Sender<()>>,
) -> HttpResponse {
    if update.coeffs.len() > 5 || update.coeffs.is_empty() {
        return HttpResponse::BadRequest().body("Number of coefficients must be between 1 and 5.");
    }
    let mut new_coeffs = update.coeffs.clone();
    new_coeffs.reverse();

    let mut coeffs_lock = coeffs.lock().unwrap();
    *coeffs_lock = new_coeffs;

    repaint_tx.send(()).unwrap();

    HttpResponse::Ok().finish()
}

async fn run_server(coeffs: Arc<Mutex<Vec<f64>>>, repaint_tx: mpsc::Sender<()>) -> std::io::Result<()> {
    HttpServer::new(move || {
        App::new()
            .app_data(web::Data::new(coeffs.clone()))
            .app_data(web::Data::new(repaint_tx.clone()))
            .route("/coeffs", web::post().to(update_coeffs))
    })
    .bind(("127.0.0.1", 8081))?
    .run()
    .await
}

fn main() {
    let points = vec![
        (-2.0, 4.6), (-1.8, 3.9), (-1.6, 3.8), (-1.4, 3.1), (-1.2, 3.3),
        (-1.0, 2.6), (-0.8, 2.3), (-0.6, 2.0), (-0.4, 1.9), (-0.2, 1.8),
        (0.0, 2.0), (0.2, 2.5), (0.4, 2.7), (0.6, 3.0), (0.8, 3.1),
        (1.0, 3.5), (1.2, 3.8), (1.4, 4.1), (1.6, 4.4), (1.8, 4.8),
    ];
    let coeffs = Arc::new(Mutex::new(vec![2.0, 0.0, 0.6]));

    let server_coeffs = coeffs.clone();
    let (repaint_tx, repaint_rx) = mpsc::channel();

    thread::spawn(move || {
        tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(run_server(server_coeffs, repaint_tx))
            .unwrap();
    });

    let options = NativeOptions::default();
    eframe::run_native(
        "Curve Fitter",
        options,
        Box::new(move |_cc| Box::new(MyApp::new(points, coeffs, repaint_rx))),
    )
    .unwrap();
}

struct MyApp {
    points: Vec<(f64, f64)>,
    coeffs: Arc<Mutex<Vec<f64>>>,
    repaint_rx: mpsc::Receiver<()>,
}

impl MyApp {
    fn new(points: Vec<(f64, f64)>, coeffs: Arc<Mutex<Vec<f64>>>, repaint_rx: mpsc::Receiver<()>) -> Self {
        Self { points, coeffs, repaint_rx }
    }
}

impl eframe::App for MyApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.repaint_rx.try_recv().is_ok() {
            ctx.request_repaint();
        }

        let mut coeffs = self.coeffs.lock().unwrap();
        
        TopBottomPanel::top("controls").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label("Coefficients:");
                if ui.button("-").clicked() && coeffs.len() > 1 {
                    coeffs.pop();
                }
                if ui.button("+").clicked() && coeffs.len() < 5 {
                    coeffs.push(0.0);
                }
            });

            let mut polynomial_parts: Vec<String> = Vec::new();
            for (i, &coeff) in coeffs.iter().enumerate().rev() {
                if coeff.abs() < 1e-6 {
                    continue;
                }

                let sign = if coeff > 0.0 {
                    if polynomial_parts.is_empty() { "" } else { " + " }
                } else {
                    " - "
                };
                
                let abs_coeff = coeff.abs();

                let term = match i {
                    0 => format!("{:.2}", abs_coeff),
                    1 => format!("{:.2}x", abs_coeff),
                    _ => format!("{:.2}x^{}", abs_coeff, i),
                };
                polynomial_parts.push(format!("{}{}", sign, term));
            }

            let polynomial_str = if polynomial_parts.is_empty() {
                "0.0".to_string()
            } else {
                polynomial_parts.join("")
            };

            ui.label(format!("y = {}", polynomial_str));

            ui.horizontal(|ui| {
                for (i, coeff) in coeffs.iter_mut().enumerate().rev() {
                    ui.add(Slider::new(coeff, -10.0..=10.0).text(format!("x^{}", i)));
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
                let y = coeffs.iter().enumerate().fold(0.0, |acc, (i, &c)| acc + c * x.powi(i as i32));
                let pos = to_screen((x, y));
                if let Some(last_pos) = last_pos {
                    painter.line_segment([last_pos, pos], (1.0, egui::Color32::BLUE));
                }
                last_pos = Some(pos);
            }

            // Calculate and display squared error
            let squared_error: f64 = self.points.iter().map(|&(px, py)| {
                let curve_y = coeffs.iter().enumerate().fold(0.0, |acc, (i, &c)| acc + c * px.powi(i as i32));
                (py - curve_y).powi(2)
            }).sum();

            let error_text = format!("Sq. Error: {:.2}", squared_error);
            let text_pos = egui::pos2(rect.right() - 100.0, rect.bottom() - 20.0);
            let font_id = TextStyle::Body.resolve(ui.style());
            painter.text(text_pos, egui::Align2::RIGHT_BOTTOM, error_text, font_id, egui::Color32::BLACK);
        });
    }
}
