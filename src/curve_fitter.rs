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
    pub features: Vec<f64>, // [x^p, x^(p-1), ..., 1] features
    pub loss: f64,         // Individual loss: (y_pred - y_actual)^2
}

#[derive(Debug, Clone)]
pub struct Derivatives {
    pub dL_dy_pred: f64,   // Derivative of loss with respect to y_pred
    pub dy_pred_d_coeffs: Vec<f64>, // Derivatives of y_pred w.r.t. each coefficient
    pub dL_d_coeffs: Vec<f64>, // Derivatives of Loss w.r.t. each coefficient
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

fn generate_random_coeffs(degree: usize) -> Vec<f64> {
    let mut rng = rand::thread_rng();
    (0..=degree)
        .map(|_| rng.gen_range(-10.0..=10.0))
        .collect()
}

fn forward_pass(points: &[Point], coeffs: &[f64]) -> Vec<FittingData> {
    if coeffs.is_empty() {
        return vec![];
    }
    let degree = coeffs.len() - 1;

    points
        .iter()
        .map(|point| {
            let x = point.x;
            let y_actual = point.y;

            let features: Vec<f64> = (0..=degree)
                .map(|i| x.powi((degree - i) as i32))
                .collect();

            let y_pred = coeffs
                .iter()
                .zip(features.iter())
                .map(|(c, f)| c * f)
                .sum();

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
            let dL_dy_pred = 2.0 * (data.y_pred - data.y_actual);

            let dy_pred_d_coeffs = data.features.clone();

            let dL_d_coeffs = dy_pred_d_coeffs
                .iter()
                .map(|d| dL_dy_pred * d)
                .collect();

            Derivatives {
                dL_dy_pred,
                dy_pred_d_coeffs,
                dL_d_coeffs,
            }
        })
        .collect()
}

fn calculate_average_derivatives(derivatives: &[Derivatives]) -> Vec<f64> {
    if derivatives.is_empty() {
        return vec![];
    }
    let num_coeffs = derivatives[0].dL_d_coeffs.len();
    if num_coeffs == 0 {
        return vec![];
    }
    let count = derivatives.len() as f64;

    let mut sums = vec![0.0; num_coeffs];
    for d in derivatives {
        for (i, d_coeff) in d.dL_d_coeffs.iter().enumerate() {
            sums[i] += d_coeff;
        }
    }

    sums.iter().map(|s| s / count).collect()
}

fn update_coefficients(coeffs: &mut [f64], avg_derivatives: &[f64], learning_rate: f64) {
    for (coeff, deriv) in coeffs.iter_mut().zip(avg_derivatives.iter()) {
        *coeff -= learning_rate * deriv;
    }
}

pub async fn setup_fitting_process(degree: usize) -> Result<Vec<f64>, Box<dyn Error>> {
    if degree > 5 {
        return Err("Degree cannot be greater than 5".into());
    }
    let client = Client::new();

    let new_coeffs = generate_random_coeffs(degree);

    update_remote_coeffs(&client, &new_coeffs).await?;

    println!(
        "Fitting setup complete with initial coefficients for degree {}: {:?}",
        degree, new_coeffs
    );

    Ok(new_coeffs)
}

pub async fn run_fitting_process() -> Result<Vec<FittingData>, Box<dyn Error>> {
    let client = Client::new();
    let learning_rate = 0.05;

    // 1. Fetch points from the server
    let points = get_points(&client).await?;

    // 2. Fetch current coefficients from the server
    let mut current_coeffs = match get_current_coeffs(&client).await {
        Ok(coeffs) if !coeffs.is_empty() => coeffs,
        _ => vec![0.0, 0.0, 0.0], // Default values if fetch fails or is empty
    };

    println!("Current coefficients: {:?}", current_coeffs);

    // 3. Perform the forward pass with the current coefficients
    let fitting_data = forward_pass(&points, &current_coeffs);

    if fitting_data.is_empty() {
        return Ok(fitting_data);
    }

    // 4. Calculate the loss
    let loss = calculate_loss(&fitting_data);
    println!("Current loss: {}", loss);

    // 5. Calculate derivatives for backpropagation
    let derivatives = backpropagation(&fitting_data);

    // 6. Calculate average derivatives
    let avg_derivatives = calculate_average_derivatives(&derivatives);
    println!("Average derivatives: {:?}", avg_derivatives);

    // 7. Update coefficients using gradient descent
    update_coefficients(&mut current_coeffs, &avg_derivatives, learning_rate);
    println!("Updated coefficients: {:?}", current_coeffs);

    // 8. Update the graph with the new coefficients
    update_remote_coeffs(&client, &current_coeffs).await?;

    Ok(fitting_data)
} 