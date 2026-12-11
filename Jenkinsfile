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
                    venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
                    venv/bin/pip install -r requirements.txt
                '''
            }
        }

        stage('Test') {
            steps {
                sh 'venv/bin/python -m pytest -v'
            }
        }
    }

    post {
        success {
            sh 'mkdir -p dist && python -m zipfile -c dist/adaptive-crowd-monitoring.zip src requirements.txt'
            archiveArtifacts artifacts: 'dist/*.zip', fingerprint: true
        }
    }
}
