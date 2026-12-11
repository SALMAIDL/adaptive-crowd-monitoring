pipeline {
    agent any

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Build') {
            steps {
                sh '''
                    python -m venv venv
                    venv/bin/pip install --upgrade pip
                    venv/bin/pip install -r requirements.txt
                    venv/bin/pip install pytest
                '''
            }
        }

        stage('Test') {
            steps {
                sh 'venv/bin/python -m pytest -v'
            }
        }
    }
}