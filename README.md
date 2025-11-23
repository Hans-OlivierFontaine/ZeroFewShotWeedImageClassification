# Few-Shot Learning for Plant Phenology Master's Degree Project

![Project Banner](assets/MastersLogo.drawio.png)

This repository contains the code and documentation for my master's degree project on Few-Shot Learning in the realm of plant phenology. The goal of this project is to explore and develop few-shot learning techniques for predicting and analyzing plant phenology patterns using limited labeled data.

## Table of Contents

- [Introduction](#introduction)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Experiments](#experiments)
- [Results](#results)
- [Contributing](#contributing)
- [License](#license)

## Introduction

Plant phenology is the study of seasonal life cycle events in plants, such as flowering, leaf emergence, and fruit ripening. Accurate prediction of these events is crucial for understanding ecological processes and making informed decisions related to agriculture and climate change. Few-shot learning techniques, which excel in making predictions with limited labeled data, offer a promising approach to tackle the challenges posed by the scarcity of annotated phenology data.

In this project, we aim to leverage few-shot learning algorithms to predict plant phenology events using only a small number of labeled samples. We explore various state-of-the-art few-shot learning architectures and adapt them to the specific task of plant phenology prediction.

## Project Structure

```
|- data/                   # Dataset and preprocessing code
|- models/                 # Few-shot learning models and utilities
|- experiments/            # Python scripts for isolated experiments
|- outputs/                # Experimental results, graphs, and summaries
|- README.md               # Project overview and instructions
|- LICENSE                 # Project license information
```

## Installation

1. Clone this repository to your local machine using:

   ```
   git clone https://gitlab.com/Hans-OlivierFontaine/mastershans.git
   ```

2. Navigate to the project directory:

   ```
   cd mastershans/
   ```

3. Set up a virtual environment (optional but recommended):

   ```
   python3 -m venv venv
   source venv/bin/activate
   ```

4. Install the required dependencies:

   ```
   pip install -r requirements.txt
   ```

## Usage

1. Prepare your plant phenology dataset and place it in the `data/` directory.
2. Preprocess the dataset using the provided preprocessing scripts.
3. Train and evaluate the few-shot learning models using the provided scripts in the `models/` directory.

## Experiments

The `experiments/` directory contains isolated Python scripts that allow you to test specific aspects of the project. Each script focuses on a particular experiment or technique related to few-shot learning and plant phenology prediction. Instructions for running each experiment can be found within the scripts themselves.

## Outputs

We will document the outputs of our experiments and analyses in the `outputs/` directory. This includes visualizations, graphs, and summary reports showcasing the performance of different few-shot learning models in predicting plant phenology events.

## Contributing

We welcome contributions to this project! If you would like to contribute, please fork the repository, create a new branch for your feature or fix, make your changes, and submit a pull request. For major changes, please open an issue to discuss your ideas first.

## License

This project is licensed under the [MIT License](LICENSE).

---

By: Hans-Olivier Fontaine
Contact: Hans-Olivier.Fontaine@USherbrooke.ca