"""
Seed data for demo purposes - populates the memory system with realistic agent context.
"""

MEMORY_SEEDS = [
    # SYSTEM memories - agent capabilities
    {
        "type": "SYSTEM",
        "content": "Available tools: read, write, edit, exec, process, web_fetch, image, message. Exec runs shell commands with PTY support. Write/edit create or overwrite files. Read shows file contents with line numbers.",
        "tags": "tools,capabilities,available"
    },
    {
        "type": "SYSTEM",
        "content": "Error handling pattern: When encountering an error, first check the error type. For AttributeError, verify object has the attribute and it's spelled correctly. For ImportError, check PYTHONPATH and virtual environment. For database errors, check connection string and driver installation.",
        "tags": "error,handling,debugging"
    },
    {
        "type": "SYSTEM",
        "content": "SQLAlchemy async sessions require special handling: session.begin() is async, use await session.commit() not session.commit(). The AsyncSession object doesn't have synchronous commit(). Always use async context managers: async with session.begin():",
        "tags": "sqlalchemy,async,database,session"
    },
    {
        "type": "SYSTEM",
        "content": "Agent prefers: Grokking-style explanations (conversational, illustrated), beginner-friendly. Dislikes dry reference docs. Daily tech briefing rotates through: System Design, APIs, Data Engineering, ML basics.",
        "tags": "preferences,style,learning"
    },
    
    # LONG_TERM memories - past projects and lessons
    {
        "type": "LONG_TERM",
        "content": "Completed: FastAPI REST API project with SQLAlchemy. Key pattern used: dependency injection for database session. Route example: @app.post('/users') async def create_user(user: UserCreate, db: AsyncSession = Depends(get_db)): ... Used alembic for migrations.",
        "tags": "fastapi,rest,sqlalchemy,project,done"
    },
    {
        "type": "LONG_TERM",
        "content": "Lesson learned: When using SQLAlchemy with FastAPI and async, always ensure the session is properly closed after each request. Leaked sessions cause 'AsyncSession' object has no attribute 'commit' errors. Use dependency injection with yield for proper cleanup.",
        "tags": "lesson,sqlalchemy,fastapi,error,fix"
    },
    {
        "type": "LONG_TERM",
        "content": "Built authentication system with JWT. Token stored in Authorization header as 'Bearer <token>'. Middleware validates token on protected routes. Secret key stored in environment variable JWT_SECRET.",
        "tags": "auth,jwt,token,security"
    },
    {
        "type": "LONG_TERM",
        "content": "Project: OpenStitch (stitch-clone) at https://github.com/Jai0401/openstitch. Stack: Python FastAPI backend, modern frontend. Live at litterbox URL mentioned in user context.",
        "tags": "openstitch,project,github,user"
    },
    {
        "type": "LONG_TERM",
        "content": "Bug fix pattern: 'AsyncSession' object has no attribute 'commit' - This happens when using sync commit() on async session. Fix: use await session.commit() or session.begin().commit() in async context.",
        "tags": "bug,async,sqlalchemy,fix"
    },
    {
        "type": "LONG_TERM",
        "content": "Learned: When building a new project, set up logging first. Use structured logging with context. Store logs to file and console. This saves hours of debugging time later.",
        "tags": "logging,debugging,best-practice"
    },
    
    # SHORT_TERM memories - current session context
    {
        "type": "SHORT_TERM",
        "content": "Current task: Building Agentic Memory Manager system. This is a memory augmentation service for AI agents. Architecture: Memory Manager agent separate from main agent. Main agent calls /memory/augment when stuck.",
        "tags": "current-task,memory-manager,agent"
    },
    {
        "type": "SHORT_TERM",
        "content": "Working on FastAPI backend with SQLite. Tables: short_term_memory, long_term_memory, system_context. Using TF-IDF embeddings via scikit-learn for semantic search. MiniMax API for gap detection.",
        "tags": "fastapi,sqlite,embeddings,minimax"
    },
    {
        "type": "SHORT_TERM",
        "content": "UI design: Dark terminal theme with indigo accents. Two-panel layout - left is Main Agent, right is Memory Manager. Uses Tailwind CSS via CDN. Single HTML file.",
        "tags": "ui,design,tailwind,dark"
    }
]

def get_seed_memories():
    return MEMORY_SEEDS