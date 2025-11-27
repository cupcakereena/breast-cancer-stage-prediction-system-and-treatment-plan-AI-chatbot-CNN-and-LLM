"""
Simple FastAPI server for testing
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

app = FastAPI(title="Smart Breast Cancer Care System API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {
        "message": "Smart Breast Cancer Care System API",
        "version": "1.0.0",
        "status": "running"
    }

@app.get("/healthz")
async def health_check():
    return {"status": "healthy"}

@app.get("/api/auth/me")
async def get_user():
    return {
        "id": "test-user",
        "name": "Test User",
        "email": "test@example.com",
        "role": "patient"
    }

@app.post("/api/auth/register")
async def register():
    return {"message": "Registration successful"}

@app.post("/api/auth/login")
async def login():
    return {
        "access_token": "test-token",
        "token_type": "bearer",
        "user_info": {
            "id": "test-user",
            "name": "Test User",
            "email": "test@example.com",
            "role": "patient"
        }
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
