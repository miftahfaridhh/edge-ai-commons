-- Initialize Edge AI Database
-- This script runs on first database creation

-- Enable UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Create schemas for different projects
CREATE SCHEMA IF NOT EXISTS detection;
CREATE SCHEMA IF NOT EXISTS attendance;
CREATE SCHEMA IF NOT EXISTS alpr;

-- Grant permissions
GRANT ALL ON SCHEMA detection TO edgeai;
GRANT ALL ON SCHEMA attendance TO edgeai;
GRANT ALL ON SCHEMA alpr TO edgeai;

-- Create common tables

-- System configuration
CREATE TABLE IF NOT EXISTS system_config (
    id SERIAL PRIMARY KEY,
    key VARCHAR(255) UNIQUE NOT NULL,
    value TEXT,
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Audit log
CREATE TABLE IF NOT EXISTS audit_log (
    id SERIAL PRIMARY KEY,
    table_name VARCHAR(255) NOT NULL,
    record_id INTEGER,
    action VARCHAR(50) NOT NULL,
    old_data JSONB,
    new_data JSONB,
    user_id VARCHAR(255),
    ip_address VARCHAR(45),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create index for audit log
CREATE INDEX idx_audit_log_table ON audit_log(table_name);
CREATE INDEX idx_audit_log_created ON audit_log(created_at);

-- Insert default configuration
INSERT INTO system_config (key, value, description) VALUES
    ('app.name', 'Edge AI Commons', 'Application name'),
    ('app.version', '0.1.0', 'Application version'),
    ('inference.default_device', 'cuda:0', 'Default inference device'),
    ('inference.batch_size', '1', 'Default batch size'),
    ('video.default_fps', '30', 'Default video FPS'),
    ('video.default_resolution', '640x480', 'Default video resolution')
ON CONFLICT (key) DO NOTHING;

-- Function to update timestamp
CREATE OR REPLACE FUNCTION update_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Create trigger for system_config
CREATE TRIGGER trigger_system_config_updated
    BEFORE UPDATE ON system_config
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at();

COMMENT ON TABLE system_config IS 'System configuration key-value store';
COMMENT ON TABLE audit_log IS 'Audit log for tracking changes';
