using Microsoft.ML;
using Microsoft.ML.Transforms.Text;
using System.Diagnostics;
using System.Diagnostics.Contracts;
using System.Diagnostics.Metrics;
using System.Reflection;
using System.Text.RegularExpressions;


namespace MLApp
{
    internal class Program
    {
        static void Main(string[] args)
        {
            string directory = @"..\..\..\sample_log.txt";
            var logArray = ParseLogFile(directory);

            var mlContext = new MLContext();
            IDataView dataView = mlContext.Data.LoadFromEnumerable(logArray);

            var trainedModel = TrainModel(mlContext, dataView);
            SaveModel(mlContext, trainedModel, dataView);

            var predictionEngine = mlContext.Model.CreatePredictionEngine<LogEntry, LogAnalyzedOutput>(trainedModel);

            while (true)
            {
                Console.WriteLine("Select one option:\n1. Manual \n2. Read from file");
                string response = Console.ReadLine();
                if (response == "1")
                {
                    Console.WriteLine("Log message structure: [2026-03-30 10:00:31] WARN CPU usage high");
                    string userInput = Console.ReadLine();

                    var logMessage = ParseMessage(userInput);
                    
                    PredictOutcome(mlContext, predictionEngine, logMessage);
                }
                else if (response == "2")
                {
                    string currentDir = Directory.GetCurrentDirectory();
                    //string[] url = currentDir.Split("\\", StringSplitOptions.RemoveEmptyEntries);
                    //string lastDirectory = url.Length > 0 ? url[^1] : "";
                    string[] files = System.IO.Directory.GetFiles(currentDir);
                    foreach (var file in files)
                    {
                        if (file.IndexOf("data.txt") > 0)
                        {
                            var parsedFile = ParseLogFile(file);
                            foreach (var logRow in parsedFile)
                            {
                                PredictOutcome(mlContext, predictionEngine, logRow);
                            }
                            Console.WriteLine("Is the output correct?");
                            var outputAnswer = Console.ReadLine().ToLower();
                            if (outputAnswer.Equals("yes"))
                            {

                            }
                        }
                    }
                }
                else Console.WriteLine("Invalid input, try again.");
            }           
        }
        
        private static ITransformer TrainModel(MLContext mlContext, IDataView dataView)
        {
            var pipeline = mlContext.Transforms.Text.FeaturizeText(outputColumnName: "Message", inputColumnName: nameof(LogEntry.Message))
                .Append(mlContext.Transforms.Categorical.OneHotEncoding(inputColumnName: "MessageType", outputColumnName: nameof(LogEntry.MessageType)))
                .Append(mlContext.Transforms.Concatenate("Features", "Message", "MessageType"))
                .Append(mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(labelColumnName: nameof(LogEntry.IsError), featureColumnName: "Features"));

            return pipeline.Fit(dataView);
        }

        private static void SaveModel(MLContext mlContext,ITransformer trainedModel, IDataView dataView)
        {
            string modelFolder = "Models";
            if (!Directory.Exists(modelFolder))
                Directory.CreateDirectory(modelFolder);

            string modelPath = Path.Combine(modelFolder, "LogAnalyzerMLModel.zip");
            Console.WriteLine("ModelPath: " + modelPath);
            mlContext.Model.Save(trainedModel, dataView.Schema, modelPath);
        }

        private static void PredictOutcome(MLContext mlContext, PredictionEngine<LogEntry,LogAnalyzedOutput> predictionEngine ,LogEntry logEntry)
        {
            LogAnalyzedOutput prediction = predictionEngine.Predict(logEntry);

            Console.WriteLine($"Prediction anomaly: {prediction.IsAnomaly} with the probability: {prediction.Probability}");
        }

        private static List<LogEntry> ParseLogFile(string directory)
        {
            List<LogEntry> EntryArray = new List<LogEntry>();
            using StreamReader sr = new StreamReader(directory);
            //var regex = new Regex(@"\[(?<timestamp>.*?)\]\s(?<type>\w+)\s(?<message>.*)");
            string line = sr.ReadLine();

            while (line != null)
            { 
                LogEntry newLogRow = ParseMessage(line);

                EntryArray.Add(newLogRow);

                line = sr.ReadLine();
            }
            return EntryArray;
        }

        private static void AppendTrainingFile()
        {
            // append correct messages to sample_log.txt
        }

        private static LogEntry ParseMessage(string logLine)
        {
            string timestamp = logLine.Substring(0, 19); //not used for anything at the moment

            int infoStart = timestamp.Length + 1;
            int infoEnd = logLine.IndexOf(' ', infoStart);
            string messageType = logLine.Substring(infoStart, infoEnd - infoStart).Trim().ToUpper();

            string message = logLine.Substring(infoEnd + 1).Trim();

            LogEntry newLogRow = new LogEntry
            {
                MessageType = messageType,
                Message = message,
                IsError = messageType == "ERROR" ? true : false  //TODO: rethink logic as error != anomaly
            };

            return newLogRow;
        }
    }
}
//Logic:
//IF anomaly AND InfoType == INFO
//→ "Unexpected failure message in INFO log"

//IF anomaly AND unknown pattern
//→ "Rare or unseen log message"

//IF not anomaly
//→ "Matches known log patterns"