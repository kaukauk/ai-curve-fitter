use std::thread;
use std::sync::mpsc;
use eframe::{egui, NativeOptions};
use egui::{CentralPanel, Slider, TopBottomPanel, TextStyle};
use std::sync::{Arc, Mutex};
use actix_web::{web, App, HttpResponse, HttpServer};
use serde::{Deserialize, Serialize};

mod curve_fitter;

#[derive(Deserialize, Serialize, Clone, Copy)]
struct Point {
    x: f64,
    y: f64,
}

#[derive(Deserialize, Serialize)]
struct Coeffs {
    coeffs: Vec<f64>,
}

async fn update_coeffs(
    coeffs: web::Data<Arc<Mutex<Vec<f64>>>>,
    update: web::Json<Coeffs>,
    ctx: web::Data<egui::Context>,
) -> HttpResponse {
    if update.coeffs.len() > 5 || update.coeffs.is_empty() {
        return HttpResponse::BadRequest().body("Number of coefficients must be between 1 and 5.");
    }
    let mut new_coeffs = update.coeffs.clone();
    new_coeffs.reverse();

    let mut coeffs_lock = coeffs.lock().unwrap();
    *coeffs_lock = new_coeffs;

    ctx.request_repaint();

    HttpResponse::Ok().finish()
}

async fn get_points(points: web::Data<Arc<Mutex<Vec<Point>>>>) -> HttpResponse {
    let points_lock = points.lock().unwrap();
    HttpResponse::Ok().json(&*points_lock)
}

#[derive(Deserialize)]
struct FitRequest {
    degree: usize,
}

async fn fitting_setup_handler(fit_request: web::Query<FitRequest>) -> HttpResponse {
    if fit_request.degree > 5 {
        return HttpResponse::BadRequest().body("Degree must be between 0 and 5.");
    }
    match curve_fitter::setup_fitting_process(fit_request.degree).await {
        Ok(coeffs) => HttpResponse::Ok().json(coeffs),
        Err(e) => HttpResponse::InternalServerError().body(e.to_string()),
    }
}

async fn fit_curve_handler() -> HttpResponse {
    match curve_fitter::run_fitting_process().await {
        Ok(results) => HttpResponse::Ok().json(results),
        Err(e) => HttpResponse::InternalServerError().body(e.to_string()),
    }
}

async fn get_current_coeffs(coeffs: web::Data<Arc<Mutex<Vec<f64>>>>) -> HttpResponse {
    let coeffs_lock = coeffs.lock().unwrap();
    HttpResponse::Ok().json(Coeffs {
        coeffs: coeffs_lock.clone(),
    })
}

async fn run_server(
    coeffs: Arc<Mutex<Vec<f64>>>,
    points: Arc<Mutex<Vec<Point>>>,
    ctx: egui::Context,
) -> std::io::Result<()> {
    HttpServer::new(move || {
        App::new()
            .app_data(web::Data::new(coeffs.clone()))
            .app_data(web::Data::new(points.clone()))
            .app_data(web::Data::new(ctx.clone()))
            .route("/coeffs", web::post().to(update_coeffs))
            .route("/current_coeffs", web::get().to(get_current_coeffs))
            .route("/fit_curve", web::get().to(fit_curve_handler))
            .route("/fitting_setup", web::get().to(fitting_setup_handler))
            .route("/points", web::get().to(get_points))
    })
    .bind(("127.0.0.1", 8081))?
    .run()
    .await
}

fn main() {
    let points = Arc::new(Mutex::new(vec![
        Point { x: -2.0, y: 4.6 },
        Point { x: -1.8, y: 3.9 },
        Point { x: -1.6, y: 3.8 },
        Point { x: -1.4, y: 3.1 },
        Point { x: -1.2, y: 3.3 },
        Point { x: -1.0, y: 2.6 },
        Point { x: -0.8, y: 2.3 },
        Point { x: -0.6, y: 2.0 },
        Point { x: -0.4, y: 1.9 },
        Point { x: -0.2, y: 1.8 },
        Point { x: 0.0, y: 2.0 },
        Point { x: 0.2, y: 2.5 },
        Point { x: 0.4, y: 2.7 },
        Point { x: 0.6, y: 3.0 },
        Point { x: 0.8, y: 3.1 },
        Point { x: 1.0, y: 3.5 },
        Point { x: 1.2, y: 3.8 },
        Point { x: 1.4, y: 4.1 },
        Point { x: 1.6, y: 4.4 },
        Point { x: 1.8, y: 4.8 },
    ]));

    // Update the coefficients with random values
    let coeffs = Arc::new(Mutex::new(vec![0.0, 0.0, 0.0]));

    let server_coeffs = coeffs.clone();
    let server_points = points.clone();
    let (ctx_tx, ctx_rx) = mpsc::channel();

    thread::spawn(move || {
        let ctx = ctx_rx.recv().unwrap();
        tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(run_server(server_coeffs, server_points, ctx))
            .unwrap();
    });

    let options = NativeOptions::default();
    eframe::run_native(
        "Curve Fitter",
        options,
        Box::new(move |cc| {
            ctx_tx.send(cc.egui_ctx.clone()).unwrap();
            Box::new(MyApp::new(points, coeffs))
        }),
    )
    .unwrap();
}

struct MyApp {
    points: Arc<Mutex<Vec<Point>>>,
    coeffs: Arc<Mutex<Vec<f64>>>,
}

impl MyApp {
    fn new(points: Arc<Mutex<Vec<Point>>>, coeffs: Arc<Mutex<Vec<f64>>>) -> Self {
        Self { points, coeffs }
    }
}

impl eframe::App for MyApp {
    fn update(&mut self, _ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let mut coeffs = self.coeffs.lock().unwrap();
        let points = self.points.lock().unwrap();

        TopBottomPanel::top("controls").show(_ctx, |ui| {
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

        CentralPanel::default().show(_ctx, |ui| {
            let painter = ui.painter();
            let rect = ui.max_rect();

            let to_screen = |(x, y): (f64, f64)| -> egui::Pos2 {
                let x = rect.left() + (x as f32 + 3.0) / 6.0 * rect.width();
                let y = rect.bottom() - (y as f32 / 6.0 * rect.height());
                egui::pos2(x, y)
            };

            // Draw points
            for &p in points.iter() {
                let pos = to_screen((p.x, p.y));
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
            let squared_error: f64 = points
                .iter()
                .map(|&p| {
                    let curve_y = coeffs
                        .iter()
                        .enumerate()
                        .fold(0.0, |acc, (i, &c)| acc + c * p.x.powi(i as i32));
                    (p.y - curve_y).powi(2)
                })
                .sum();

            let error_text = format!("Sq. Error: {:.2}", squared_error);
            let text_pos = egui::pos2(rect.right() - 100.0, rect.bottom() - 20.0);
            let font_id = TextStyle::Body.resolve(ui.style());
            painter.text(text_pos, egui::Align2::RIGHT_BOTTOM, error_text, font_id, egui::Color32::BLACK);
        });
    }
}
