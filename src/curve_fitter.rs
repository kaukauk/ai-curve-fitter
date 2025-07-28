use rand::Rng;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::error::Error;

#[derive(Clone, Copy, Deserialize, Serialize)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

#[derive(Serialize, Deserialize)]
struct Coeffs {
    coeffs: Vec<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FittingData {
    pub x: f64,            // Original x coordinate
    pub y_actual: f64,     // Original y coordinate
    pub y_pred: f64,       // Predicted y coordinate
    pub features: Vec<f64>, // [x^2, x, 1] features
    pub loss: f64,         // Individual loss: (y_pred - y_actual)^2
}

#[derive(Debug, Clone)]
pub struct Derivatives {
    pub dL_dy_pred: f64,   // Derivative of loss with respect to y_pred
    pub dy_pred_da: f64,   // Derivative of y_pred with respect to a (x^2)
    pub dy_pred_db: f64,   // Derivative of y_pred with respect to b (x)
    pub dy_pred_dc: f64,   // Derivative of y_pred with respect to c (1)
    pub dL_da: f64,        // Derivative of loss with respect to a
    pub dL_db: f64,        // Derivative of loss with respect to b
    pub dL_dc: f64,        // Derivative of loss with respect to c
}

async fn get_points(client: &Client) -> Result<Vec<Point>, reqwest::Error> {
    client
        .get("http://127.0.0.1:8081/points")
        .send()
        .await?
        .json()
        .await
}

async fn get_current_coeffs(client: &Client) -> Result<Vec<f64>, Box<dyn Error>> {
    let response = client
        .get("http://127.0.0.1:8081/current_coeffs")
        .send()
        .await?;
    
    let coeffs: Coeffs = response.json().await?;
    // The coefficients are stored in reverse order in the UI (highest power first)
    // But our model expects them as [a, b, c] for ax² + bx + c
    // So we need to reverse them back
    let mut reversed_coeffs = coeffs.coeffs;
    reversed_coeffs.reverse();
    Ok(reversed_coeffs)
}

async fn update_remote_coeffs(client: &Client, coeffs: &[f64]) -> Result<(), reqwest::Error> {
    // The UI expects coefficients in reverse order (highest power first)
    // But our model uses them as [a, b, c] for ax² + bx + c
    // So we need to reverse them before sending
    let mut reversed_coeffs = coeffs.to_vec();
    reversed_coeffs.reverse();
    
    client
        .post("http://127.0.0.1:8081/coeffs")
        .json(&Coeffs {
            coeffs: reversed_coeffs,
        })
        .send()
        .await?
        .error_for_status()?;
    Ok(())
}

fn generate_random_coeffs() -> Vec<f64> {
    let mut rng = rand::thread_rng();
    vec![
        rng.gen_range(-10.0..=10.0), // a
        rng.gen_range(-10.0..=10.0), // b
        rng.gen_range(-10.0..=10.0), // c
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
            let error = y_pred - y_actual;
            let loss = error * error;
            
            FittingData {
                x,
                y_actual,
                y_pred,
                features,
                loss,
            }
        })
        .collect()
}

fn calculate_loss(fitting_data: &[FittingData]) -> f64 {
    // Mean Squared Error loss - now using the pre-calculated loss for each point
    fitting_data
        .iter()
        .map(|data| data.loss)
        .sum::<f64>() / fitting_data.len() as f64
}

fn backpropagation(fitting_data: &[FittingData]) -> Vec<Derivatives> {
    fitting_data
        .iter()
        .map(|data| {
            // Calculate dL/dy_pred = 2*(y_pred - y_actual)
            let dL_dy_pred = 2.0 * (data.y_pred - data.y_actual);
            
            // Derivatives of y_pred with respect to coefficients
            let dy_pred_da = data.features[0]; // x^2
            let dy_pred_db = data.features[1]; // x
            let dy_pred_dc = data.features[2]; // 1
            
            // Chain rule to get derivatives of loss with respect to coefficients
            let dL_da = dL_dy_pred * dy_pred_da;
            let dL_db = dL_dy_pred * dy_pred_db;
            let dL_dc = dL_dy_pred * dy_pred_dc;
            
            Derivatives {
                dL_dy_pred,
                dy_pred_da,
                dy_pred_db,
                dy_pred_dc,
                dL_da,
                dL_db,
                dL_dc,
            }
        })
        .collect()
}

fn calculate_average_derivatives(derivatives: &[Derivatives]) -> (f64, f64, f64) {
    let count = derivatives.len() as f64;
    
    let sum_dL_da = derivatives.iter().map(|d| d.dL_da).sum::<f64>();
    let sum_dL_db = derivatives.iter().map(|d| d.dL_db).sum::<f64>();
    let sum_dL_dc = derivatives.iter().map(|d| d.dL_dc).sum::<f64>();
    
    (sum_dL_da / count, sum_dL_db / count, sum_dL_dc / count)
}

fn update_coefficients(coeffs: &mut [f64], avg_derivatives: (f64, f64, f64), learning_rate: f64) {
    // Multiply derivatives by -1 and apply learning rate
    coeffs[0] -= learning_rate * avg_derivatives.0;
    coeffs[1] -= learning_rate * avg_derivatives.1;
    coeffs[2] -= learning_rate * avg_derivatives.2;
}

pub async fn setup_fitting_process() -> Result<Vec<f64>, Box<dyn Error>> {
    let client = Client::new();

    // 1. Generate new random coefficients
    let new_coeffs = generate_random_coeffs();
    
    // 2. Update the graph by sending the new coefficients back to the server
    update_remote_coeffs(&client, &new_coeffs).await?;
    
    println!("Fitting setup complete with initial coefficients: {:?}", new_coeffs);
    
    Ok(new_coeffs)
}

pub async fn run_fitting_process() -> Result<Vec<FittingData>, Box<dyn Error>> {
    let client = Client::new();
    let learning_rate = 0.01;

    // 1. Fetch points from the server
    let points = get_points(&client).await?;

    // 2. Fetch current coefficients from the server
    let mut current_coeffs = match get_current_coeffs(&client).await {
        Ok(coeffs) => coeffs,
        Err(_) => vec![0.0, 0.0, 0.0], // Default values if fetch fails
    };
    
    println!("Current coefficients: {:?}", current_coeffs);
    
    // 3. Perform the forward pass with the current coefficients
    let fitting_data = forward_pass(&points, &current_coeffs);
    
    // 4. Calculate the loss
    let loss = calculate_loss(&fitting_data);
    println!("Current loss: {}", loss);

    // 5. Calculate derivatives for backpropagation
    let derivatives = backpropagation(&fitting_data);
    println!("Calculated derivatives for {} points", derivatives.len());
    
    // 6. Calculate average derivatives
    let avg_derivatives = calculate_average_derivatives(&derivatives);
    println!("Average derivatives:");
    println!("  dL/da: {}", avg_derivatives.0);
    println!("  dL/db: {}", avg_derivatives.1);
    println!("  dL/dc: {}", avg_derivatives.2);
    
    // 7. Update coefficients using gradient descent
    update_coefficients(&mut current_coeffs, avg_derivatives, learning_rate);
    println!("Updated coefficients: {:?}", current_coeffs);
    
    // 8. Update the graph with the new coefficients
    update_remote_coeffs(&client, &current_coeffs).await?;

    Ok(fitting_data)
} 