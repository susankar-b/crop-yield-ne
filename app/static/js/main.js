let stateDistrictMap = {};

// Helper to build <option> list
function listToOptions(list, firstLabel) {
  let html = `<option value="">${firstLabel}</option>`;
  list.forEach((item) => {
    html += `<option value="${item}">${item}</option>`;
  });
  return html;
}

function init() {
  // Load state-district map
  fetch("/stateDistrictMap")
    .then((res) => res.json())
    .then((data) => {
      stateDistrictMap = data.result || {};
      const states = Object.keys(stateDistrictMap).sort();
      const stateSelect = document.getElementById("stateName");
      stateSelect.innerHTML = listToOptions(states, "Select State");

      // set default district text
      document.getElementById("districtName").innerHTML =
        "<option value=''>Select State First</option>";
    })
    .catch((err) => {
      console.error("Error loading state map", err);
    });

  // Load seasons
  fetch("/options?param=Season")
    .then((res) => res.json())
    .then((data) => {
      const seasonSelect = document.getElementById("season");
      seasonSelect.innerHTML = listToOptions(
        data.result || [],
        "Select Season"
      );
    })
    .catch((err) => {
      console.error("Error loading seasons", err);
    });

  // Load crops
  fetch("/options?param=Crop")
    .then((res) => res.json())
    .then((data) => {
      const cropSelect = document.getElementById("crop");
      cropSelect.innerHTML = listToOptions(
        data.result || [],
        "All Crops (leave blank)"
      );
    })
    .catch((err) => {
      console.error("Error loading crops", err);
    });

  // Load algorithm comparison table
  loadAlgorithmMetrics();
}

function stateSelected() {
  const state = document.getElementById("stateName").value;
  const districtSelect = document.getElementById("districtName");

  if (!state) {
    districtSelect.innerHTML = "<option value=''>Select State First</option>";
  } else {
    const districts = stateDistrictMap[state] || [];
    districtSelect.innerHTML = listToOptions(districts, "Select District");
  }
}

function predict() {
  const resultsDiv = document.getElementById("results");
  resultsDiv.textContent = "Predicting...";

  const state = document.getElementById("stateName").value;
  const district = document.getElementById("districtName").value;
  const season = document.getElementById("season").value;
  const crop = document.getElementById("crop").value;
  const year = document.getElementById("year").value;

  if (!state) {
    resultsDiv.textContent = "Please select a state.";
    return;
  }
  if (!district) {
    resultsDiv.textContent = "Please select a district.";
    return;
  }
  if (!season) {
    resultsDiv.textContent = "Please select a season.";
    return;
  }
  if (!year) {
    resultsDiv.textContent = "Please enter a year.";
    return;
  }

  const body = {
    district: district,
    season: season,
    year: parseInt(year, 10),
    crop: crop || null,
  };

  fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  })
    .then((res) => {
      if (!res.ok) {
        throw new Error("Server error");
      }
      return res.json();
    })
    .then((data) => {

      console.log("Prediction response:", data);

      const crops = data.result;

      if (!crops || crops.length === 0) {
        resultsDiv.textContent = "No predictions available.";
        return;
      }

      document.getElementById("tempValue").textContent = data.temperature;
      document.getElementById("rainValue").textContent = data.rainfall;

     

      let html = "<table><tr><th>Crop</th><th>Yield (t/ha)</th></tr>";
      crops.forEach((row) => {
        const yieldValue = parseFloat(row[1]) || 0;
        html += `<tr><td>${row[0]}</td><td>${yieldValue.toFixed(2)}</td></tr>`;
      });
      html += "</table>";
      resultsDiv.innerHTML = html;
    })
    .catch((err) => {
      console.error(err);
      resultsDiv.textContent = "Error contacting server.";
    });
}

function loadAlgorithmMetrics() {
  const container = document.getElementById("algo-metrics");
  if (!container) return;

  fetch("/algoperformance")
    .then((res) => res.json())
    .then((data) => {
      const deployed = data.deployed_model_name;
      const bestByRmse = data.best_by_rmse;
      const metrics = data.metrics || {};

      if (!Object.keys(metrics).length) {
        container.textContent = "No metrics available.";
        return;
      }

      let html = "<table><tr>";
      html += "<th>Algorithm</th>";
      html += "<th>MSE</th>";
      html += "<th>MAE</th>";
      html += "<th>RMSE</th>";
      html += "<th>R²</th>";
      html += "</tr>";

      Object.entries(metrics).forEach(([name, m]) => {
        const isDeployed = name === deployed;
        const isBest = m.is_best_by_rmse;

        let label = name;
        if (isDeployed) label += " (Used in App)";
        else if (isBest) label += " (Best RMSE)";

        const highlight = isDeployed ? " style='font-weight:bold;'" : "";

        html += `<tr${highlight}>`;
        html += `<td>${label}</td>`;
        html += `<td>${m.mse.toFixed(3)}</td>`;
        html += `<td>${m.mae.toFixed(3)}</td>`;
        html += `<td>${m.rmse.toFixed(3)}</td>`;
        html += `<td>${m.r2.toFixed(3)}</td>`;
        html += "</tr>";
      });

      html += "</table>";
      container.innerHTML = html;
    })
    .catch((err) => {
      console.error("Error loading algorithm metrics", err);
      container.textContent = "Error loading algorithm metrics.";
    });
}

window.addEventListener("DOMContentLoaded", init);