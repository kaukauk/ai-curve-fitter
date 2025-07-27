use rand::Rng;
use reqwest::blocking::get;
use std::error::Error;
use serde::Deserialize;

#[derive(Clone, Copy, Deserialize)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

pub fn fit_curve(points: &[Point]) -> Vec<f64> {
    // This is a placeholder. In a real scenario, you would implement
    // a proper curve fitting algorithm here (e.g., gradient descent).
    let coeffs = generate_random_coeffs();
    
    // For now, we just return the "forward pass" with the random coefficients.
    let a = coeffs[0];
    let b = coeffs[1];
    let c = coeffs[2];

    points.iter().map(|point| {
        let x = point.x;
        a * x * x + b * x + c
    }).collect()
}

pub fn generate_random_coeffs() -> Vec<f64> {
    let mut rng = rand::thread_rng();
    vec![
        rng.gen_range(-10.0..10.0),
        rng.gen_range(-10.0..10.0),
        rng.gen_range(-10.0..10.0),
    ]
} 