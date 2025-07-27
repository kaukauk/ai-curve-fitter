use rand::Rng;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::error::Error;

#[derive(Clone, Copy, Deserialize, Serialize)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

#[derive(Serialize)]
struct Coeffs {
    coeffs: Vec<f64>,
}

async fn get_points(client: &Client) -> Result<Vec<Point>, reqwest::Error> {
    client
        .get("http://127.0.0.1:8081/points")
        .send()
        .await?
        .json()
        .await
}

async fn update_remote_coeffs(client: &Client, coeffs: &[f64]) -> Result<(), reqwest::Error> {
    client
        .post("http://127.0.0.1:8081/coeffs")
        .json(&Coeffs {
            coeffs: coeffs.to_vec(),
        })
        .send()
        .await?
        .error_for_status()?;
    Ok(())
}

fn generate_random_coeffs() -> Vec<f64> {
    let mut rng = rand::thread_rng();
    vec![
        rng.gen_range(-10.0..10.0), // a
        rng.gen_range(-10.0..10.0), // b
        rng.gen_range(-10.0..10.0), // c
    ]
}

fn forward_pass(points: &[Point], coeffs: &[f64]) -> Vec<f64> {
    let a = coeffs[0];
    let b = coeffs[1];
    let c = coeffs[2];

    points
        .iter()
        .map(|point| {
            let x = point.x;
            a * x * x + b * x + c
        })
        .collect()
}

pub async fn run_fitting_process() -> Result<Vec<f64>, Box<dyn Error>> {
    let client = Client::new();

    // 1. Fetch points from the server
    let points = get_points(&client).await?;

    // 2. Generate new random coefficients
    let new_coeffs = generate_random_coeffs();
    
    // 3. Update the graph by sending the new coefficients back to the server
    // Note: The UI expects the coefficients in reverse order [c, b, a]
    let mut reversed_coeffs = new_coeffs.clone();
    reversed_coeffs.reverse();
    update_remote_coeffs(&client, &reversed_coeffs).await?;
    
    // 4. Perform the forward pass with the new coefficients
    let results = forward_pass(&points, &new_coeffs);

    Ok(results)
} 