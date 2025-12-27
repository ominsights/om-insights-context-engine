# E2E Integration Test Suite

This directory contains end-to-end (E2E) integration tests for the OmInsights Context Engine. These tests use **REAL services** (MongoDB, Redis, LLM) to validate production-like scenarios.

## Overview

The E2E test suite validates:
- Complete request flow through all system layers
- Multi-turn conversations with memory persistence
- Streaming responses
- Error handling and resilience
- DI container lifecycle
- MCP tool execution
- Performance metrics collection
- Caching behavior
- Request validation
- Monitoring endpoints

## Prerequisites

### Required Software
- Docker and Docker Compose
- Python 3.11+
- pytest 8.3+
- hypothesis 6.0+
- pymongo 4.14+
- redis 4.0+

### Required Environment Variables

**OPENAI_API_KEY** (Required)
```bash
export OPENAI_API_KEY="your-openai-api-key"
```

**Optional Overrides**
```bash
export MONGODB_URL="mongodb://test_user:test_password@localhost:27017"
export REDIS_URL="redis://localhost:6379"
```

## Quick Start

### 1. Start Docker Services

```bash
# Start MongoDB and Redis services
docker-compose -f docker-compose.test.yml up -d

# Verify services are healthy
docker-compose -f docker-compose.test.yml ps
```

### 2. Set Environment Variables

```bash
# Set OpenAI API key (required)
export OPENAI_API_KEY="your-api-key-here"

# Or source from a file
source set_env.sh
```

### 3. Run Tests

```bash
# Run all E2E tests
pytest context_engine/tests/test_e2e_*.py -v

# Run specific test module
pytest context_engine/tests/test_e2e_request_flow.py -v

# Run with coverage
pytest context_engine/tests/test_e2e_*.py --cov=context_engine --cov-report=html

# Run property tests with statistics
pytest context_engine/tests/test_e2e_*.py -v --hypothesis-show-statistics
```

### 4. Stop Docker Services

```bash
# Stop and remove containers
docker-compose -f docker-compose.test.yml down

# Stop and remove containers + volumes (clean slate)
docker-compose -f docker-compose.test.yml down -v
```

## Test Configuration

### Test Config File
Tests use `context_engine/tests/test_config.yaml` which configures:
- Real MongoDB connection (test database)
- Real Redis connection
- Real LLM service (OpenAI)
- Caching settings
- Performance settings

### Docker Services
`docker-compose.test.yml` provides:
- **MongoDB 7.0**: Long-term summaries and conversation persistence
- **Valkey 7.2**: Session memory storage (Redis-compatible)

## Test Fixtures

### Service Fixtures
- `docker_services`: Starts/stops Docker Compose services (session scope)
- `mongodb_client`: Real MongoDB client (function scope)
- `redis_client`: Real Redis client (function scope)
- `test_container`: DI container with real services (function scope)

### Utility Fixtures
- `sample_requests`: Request factory for creating test requests
- `response_validator`: Response validation utilities
- `cleanup_test_data_fixture`: Automatic test data cleanup

### Health Check Utilities
- `wait_for_mongodb()`: Wait for MongoDB to be ready
- `wait_for_redis()`: Wait for Redis to be ready

## Test Organization

### Test Modules
- `test_fixtures_validation.py`: Validates fixtures work correctly
- `test_e2e_request_flow.py`: Complete request flow tests
- `test_e2e_memory_persistence.py`: Memory management tests
- `test_e2e_streaming.py`: Streaming response tests
- `test_e2e_error_handling.py`: Error handling tests
- `test_e2e_container_lifecycle.py`: DI container tests
- `test_e2e_tool_execution.py`: Tool execution tests
- `test_e2e_metrics.py`: Metrics collection tests
- `test_e2e_caching.py`: Caching behavior tests
- `test_e2e_validation.py`: Request validation tests
- `test_e2e_monitoring.py`: Health check and monitoring tests

## Property-Based Testing

Tests use Hypothesis for property-based testing with:
- Minimum 100 iterations per property
- Random but valid test data generation
- Universal property verification

Example:
```python
from hypothesis import given, strategies as st

@given(session_id=st.text(min_size=1, max_size=100))
def test_property_session_isolation(session_id):
    """Verify session isolation property."""
    # Test implementation
    pass
```

## Data Cleanup Strategy

### Automatic Cleanup
- Each test gets a fresh container via `test_container` fixture
- Test data is cleaned up after each test
- Service instances are preserved for performance

### Manual Cleanup
```bash
# Clean MongoDB test data
docker exec context_engine_test_mongodb mongosh \
  -u test_user -p test_password \
  --eval "use context_engine_test; db.dropDatabase();"

# Clean Redis test data
docker exec context_engine_test_redis valkey-cli FLUSHDB
```

## Troubleshooting

### Services Not Starting

**Problem**: Docker services fail to start
```bash
# Check logs
docker-compose -f docker-compose.test.yml logs

# Restart services
docker-compose -f docker-compose.test.yml restart
```

### Connection Timeouts

**Problem**: Tests timeout waiting for services
```bash
# Verify services are healthy
docker-compose -f docker-compose.test.yml ps

# Check MongoDB
docker exec context_engine_test_mongodb mongosh \
  -u test_user -p test_password \
  --eval "db.adminCommand('ping')"

# Check Redis
docker exec context_engine_test_redis valkey-cli ping
```

### MongoDB Authentication Errors

**Problem**: Authentication failed
```bash
# Verify credentials in docker-compose.test.yml
# Default: test_user / test_password

# Recreate containers
docker-compose -f docker-compose.test.yml down -v
docker-compose -f docker-compose.test.yml up -d
```

### OpenAI API Errors

**Problem**: LLM service errors
```bash
# Verify API key is set
echo $OPENAI_API_KEY

# Check API key validity
curl https://api.openai.com/v1/models \
  -H "Authorization: Bearer $OPENAI_API_KEY"
```

### Port Conflicts

**Problem**: Ports 27017 or 6379 already in use
```bash
# Check what's using the ports
lsof -i :27017
lsof -i :6379

# Stop conflicting services or change ports in docker-compose.test.yml
```

### Test Data Leakage

**Problem**: Tests interfere with each other
```bash
# Ensure cleanup fixtures are used
# Each test should use test_container or cleanup_test_data_fixture

# Manually clean between test runs
docker exec context_engine_test_mongodb mongosh \
  -u test_user -p test_password \
  --eval "use context_engine_test; db.dropDatabase();"
docker exec context_engine_test_redis valkey-cli FLUSHDB
```

## Performance Considerations

### Test Execution Time
- Full E2E suite: ~5-10 minutes (depends on LLM API latency)
- Individual test modules: ~30-60 seconds
- Property tests: ~1-2 minutes per property (100+ iterations)

### Optimization Tips
1. Run tests in parallel (if supported)
2. Use faster LLM model (gpt-4o-mini vs gpt-4)
3. Reduce property test iterations for development
4. Skip optional tests during development

## CI/CD Integration

### GitHub Actions Example
```yaml
name: E2E Tests

on: [push, pull_request]

jobs:
  e2e-tests:
    runs-on: ubuntu-latest
    
    steps:
      - uses: actions/checkout@v3
      
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.11'
      
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      
      - name: Start Docker services
        run: |
          docker-compose -f docker-compose.test.yml up -d
          sleep 10
      
      - name: Run E2E tests
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
        run: |
          pytest context_engine/tests/test_e2e_*.py -v
      
      - name: Stop Docker services
        if: always()
        run: |
          docker-compose -f docker-compose.test.yml down
```

## Best Practices

1. **Always use real services**: No mocks in E2E tests
2. **Clean up after tests**: Use cleanup fixtures
3. **Use unique identifiers**: Prevent test interference
4. **Verify side effects**: Check database state directly
5. **Test error scenarios**: Verify graceful degradation
6. **Use property testing**: Verify universal properties
7. **Monitor test performance**: Track execution time
8. **Document test intent**: Clear test names and docstrings

## Additional Resources

- [Hypothesis Documentation](https://hypothesis.readthedocs.io/)
- [pytest Documentation](https://docs.pytest.org/)
- [Docker Compose Documentation](https://docs.docker.com/compose/)
- [MongoDB Testing Guide](https://www.mongodb.com/docs/manual/tutorial/test-mongodb/)
- [Redis Testing Guide](https://redis.io/docs/management/testing/)
