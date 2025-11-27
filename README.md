# Smart Breast Cancer Care System

A complete full-stack web application for breast cancer stage prediction using ultrasound images and multilingual AI chatbot for personalized healthcare.

## Features

- **Ultrasound Image Analysis**: Upload breast ultrasound images and get automatic stage prediction (Normal/Benign/Malignant/Stage I-IV)
- **Grad-CAM Explainability**: Visual explanations showing which parts of the image influenced the prediction
- **Multilingual AI Chatbot**: Support for English, Hindi, Tamil, and Telugu with medical guidance
- **User Authentication**: Secure JWT-based authentication for patients and doctors
- **Dashboard & Analytics**: Comprehensive dashboards with charts and statistics
- **Real-time Alerts**: Critical prediction alerts and notifications
- **Responsive Design**: Mobile-friendly interface with Tailwind CSS

## Tech Stack

### Backend
- **FastAPI**: Modern Python web framework
- **TensorFlow/Keras**: ML model inference
- **SQLAlchemy**: Database ORM
- **MySQL/MongoDB**: Database options
- **JWT**: Authentication
- **OpenAI**: LLM for chatbot
- **Google Translate**: Multilingual support

### Frontend
- **React**: Modern UI framework
- **Tailwind CSS**: Utility-first CSS
- **React Router**: Client-side routing
- **Axios**: HTTP client
- **Recharts**: Data visualization
- **i18next**: Internationalization

## Quick Start

### Prerequisites
- Docker and Docker Compose
- Git

### Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd breast-cancer-care-system
   ```

2. **Copy environment file**
   ```bash
   cp backend/env.example backend/.env
   ```

3. **Configure environment variables**
   Edit `backend/.env` and add your API keys:
   ```env
   OPENAI_API_KEY=your-openai-api-key
   GOOGLE_TRANSLATE_API_KEY=your-google-translate-api-key
   ```

4. **Start the application**
   ```bash
   docker-compose up --build
   ```

5. **Access the application**
   - Frontend: http://localhost:3000
   - Backend API: http://localhost:8000
   - API Documentation: http://localhost:8000/docs

### Manual Setup (Without Docker)

#### Backend Setup
```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn src.main:app --reload
```

#### Frontend Setup
```bash
cd frontend
npm install
npm run dev
```

## API Endpoints

### Authentication
- `POST /api/auth/register` - Register new user
- `POST /api/auth/login` - Login user
- `GET /api/auth/me` - Get current user info

### Prediction
- `POST /api/predict/upload` - Upload image and get prediction
- `GET /api/predict/history` - Get prediction history
- `GET /api/predict/stats` - Get prediction statistics

### Chat
- `POST /api/chat/send` - Send message to AI chatbot
- `GET /api/chat/history` - Get chat history
- `GET /api/chat/languages` - Get supported languages

### Dashboard
- `GET /api/dashboard/overview` - Get dashboard overview
- `GET /api/dashboard/analytics` - Get analytics data
- `GET /api/dashboard/alerts` - Get user alerts

## Sample API Calls

### Register User
```bash
curl -X POST http://localhost:8000/api/auth/register \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Reena",
    "email": "reena@example.com",
    "password": "Password123",
    "role": "patient"
  }'
```

### Login
```bash
curl -X POST http://localhost:8000/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{
    "email": "reena@example.com",
    "password": "Password123"
  }'
```

### Upload Image for Prediction
```bash
curl -X POST http://localhost:8000/api/predict/upload \
  -H "Authorization: Bearer <your-token>" \
  -F "image=@/path/to/ultrasound.png"
```

### Send Chat Message
```bash
curl -X POST http://localhost:8000/api/chat/send \
  -H "Authorization: Bearer <your-token>" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What lifestyle changes should I make?",
    "language": "hi"
  }'
```

## Model Information

The application uses a pre-trained TensorFlow/Keras model (`my_model.h5`) for breast cancer stage prediction. The model expects:

- **Input**: 224x224x3 RGB images
- **Output**: 7 classes (Normal, Benign, Malignant, Stage I, Stage II, Stage III, Stage IV)
- **Preprocessing**: Resize to 224x224, normalize to [0,1]

## Database Schema

### Users Table
- `id`: Primary key
- `name`: User's full name
- `email`: Unique email address
- `password_hash`: Bcrypt hashed password
- `role`: User role (patient/doctor)
- `created_at`: Account creation timestamp

### Images Table
- `id`: Primary key
- `user_id`: Foreign key to users
- `filename`: Original filename
- `filepath`: Server file path
- `prediction_label`: Model prediction
- `prediction_score`: Confidence score
- `gradcam_path`: Grad-CAM visualization path
- `created_at`: Upload timestamp

### Chats Table
- `id`: Primary key
- `user_id`: Foreign key to users
- `language`: Chat language
- `user_query`: User's message
- `bot_response`: AI response
- `confidence`: Response confidence
- `created_at`: Chat timestamp

## Security Features

- **JWT Authentication**: Secure token-based authentication
- **Password Hashing**: Bcrypt for password security
- **Input Validation**: Pydantic models for request validation
- **File Type Validation**: Magic number checking for uploads
- **CORS Protection**: Configurable CORS settings
- **Rate Limiting**: API rate limiting to prevent abuse

## Deployment

### Cloud Deployment (AWS/GCP)

1. **Container Registry**: Push images to ECR/GCR
2. **Load Balancer**: Use ALB/GCLB for traffic distribution
3. **Database**: Use RDS/Cloud SQL for managed database
4. **Storage**: Use S3/GCS for file storage
5. **Monitoring**: Use CloudWatch/Stackdriver for monitoring

### Environment Variables for Production
```env
SECRET_KEY=your-production-secret-key
JWT_SECRET_KEY=your-production-jwt-secret
DATABASE_URL=your-production-database-url
OPENAI_API_KEY=your-openai-api-key
GOOGLE_TRANSLATE_API_KEY=your-translate-api-key
DEBUG=false
LOG_LEVEL=WARNING
```

## Testing

### Backend Tests
```bash
cd backend
python -m pytest tests/
```

### Frontend Tests
```bash
cd frontend
npm test
```

### Integration Tests
```bash
docker-compose -f docker-compose.test.yml up --build
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Medical Disclaimer

**IMPORTANT**: This application is for informational purposes only and should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult with a licensed healthcare professional for medical concerns.

## Support

For support and questions:
- Create an issue in the repository
- Contact the development team
- Check the documentation at `/docs` endpoint

## Changelog

### Version 1.0.0
- Initial release
- Breast cancer prediction model integration
- Multilingual chatbot support
- User authentication and authorization
- Dashboard and analytics
- Grad-CAM explainability
- Docker containerization
