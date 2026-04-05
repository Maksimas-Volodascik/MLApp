# MLApp: Log Analyzer

This is a simple ML.NET project used for learning purposes. 

The project analyzes logs to detect anomalies like **ERROR User logged in successfully.**  

## Project Overview

The training data has the following structure:  
**MessageType,Message,IsAnomaly**

- `MessageType` - type of log (INFO, ERROR, etc.)  
- `Message` - log message text  
- `IsAnomaly` - 0 means normal log, 1 means anomaly  

You can train the model using this data.  

The project can also analyze new logs in two ways:  

1. **Manual log insertion** - you can insert a log manually, for example:
   
**INFO Scheduled backup completed**

2. **Read log from a file** - the file should have the following structure:  
**MessageType Message**

This allows you to process multiple logs at once.  

## Requirements for Data

### Training data
- Must have `MessageType,Message,IsAnomaly`  
- `IsAnomaly` should be 0 or 1  

### Logs for analysis
- Must have `MessageType,Message`  
- Each row is a log entry to analyze  

---

This project is meant for learning and understanding how ML.NET works with text data.
