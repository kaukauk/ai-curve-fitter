use rand::Rng;
use reqwest::blocking::get;
use std::error::Error;
use serde::Deserialize;

#[derive(Clone, Copy, Deserialize)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

pub fn fit_curve(points: &[Point]) -> Vec<Point> {
    // Placeholder implementation
    points.to_vec()
}

pub fn generate_random_coeffs() -> Vec<f64> {
    let mut rng = rand::rng();
    vec![
        rng.random_range(-10.0..10.0),
        rng.random_range(-10.0..10.0),
        rng.random_range(-10.0..10.0),
    ]
}

pub fn forward_pass() -> Result<Vec<Vec<f64>>, Box<dyn Error>> {
    // Fetch points from the server
    let response = get("http://127.0.0.1:8081/points")?.text()?;
    let points: Vec<Point> = serde_json::from_str(&response)?;

    // Generate random coefficients
    let coeffs = generate_random_coeffs();
    let a = coeffs[0];
    let b = coeffs[1];
    let c = coeffs[2];

    // Evaluate polynomial for each point
    let results: Vec<Vec<f64>> = points.iter().map(|point| {
        let x = point.x;
        vec![a * x * x, b * x, c]
    }).collect();

    Ok(results)
} 