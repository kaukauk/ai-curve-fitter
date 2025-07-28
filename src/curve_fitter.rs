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

#[derive(Debug, Clone)]
pub struct FittingData {
    pub x: f64,            // Original x coordinate
    pub y_actual: f64,     // Original y coordinate
    pub y_pred: f64,       // Predicted y coordinate
    pub features: Vec<f64>, // [x^2, x, 1] features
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

fn forward_pass(points: &[Point], coeffs: &[f64]) -> Vec<FittingData> {
    let a = coeffs[0];
    let b = coeffs[1];
    let c = coeffs[2];

    points
        .iter()
        .map(|point| {
            let x = point.x;
            let y_actual = point.y;
            let features = vec![x * x, x, 1.0];
            let y_pred = a * features[0] + b * features[1] + c * features[2];
            
            FittingData {
                x,
                y_actual,
                y_pred,
                features,
            }
        })
        .collect()
}

fn calculate_loss(fitting_data: &[FittingData]) -> f64 {
    // Mean Squared Error loss
    let mse = fitting_data
        .iter()
        .map(|data| {
            let error = data.y_pred - data.y_actual;
            error * error
        })
        .sum::<f64>() / fitting_data.len() as f64;
    
    mse
}

pub async fn run_fitting_process() -> Result<Vec<FittingData>, Box<dyn Error>> {
    let client = Client::new();

    // 1. Fetch points from the server
    let points = get_points(&client).await?;

    // 2. Generate new random coefficients
    let new_coeffs = generate_random_coeffs();
    
    // 3. Update the graph by sending the new coefficients back to the server
    // The coefficients are already in the correct order: [a, b, c] for ax² + bx + c
    update_remote_coeffs(&client, &new_coeffs).await?;
    
    // 4. Perform the forward pass with the new coefficients
    let fitting_data = forward_pass(&points, &new_coeffs);
    
    // 5. Calculate the loss
    let loss = calculate_loss(&fitting_data);
    println!("Current loss: {}", loss);

    Ok(fitting_data)
} 