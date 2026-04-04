using Microsoft.ML;
using Microsoft.ML.Transforms.Text;
using System.Diagnostics;
using System.Diagnostics.Contracts;
using System.Diagnostics.Metrics;
using System.Net.WebSockets;
using System.Reflection;
using System.Text.RegularExpressions;


namespace MLApp
{
    internal class Program
    {
        static void Main(string[] args)
        {
            List<LogEntry> logArray = ParseLogFile("training_data.txt", "training");

            MLContext mlContext = new MLContext();
            
            var splitData = mlContext.Data.TrainTestSplit(mlContext.Data.LoadFromEnumerable(logArray), testFraction: 0.2);
            IDataView trainingData = splitData.TrainSet;

            var trainedModel = TrainModel(mlContext, trainingData);
            SaveModel(mlContext, trainedModel, trainingData);

            var predictionEngine = mlContext.Model.CreatePredictionEngine<LogEntry, LogAnalyzedOutput>(trainedModel);

            //Evaluate Model
            IDataView transformedTestData = trainedModel.Transform(splitData.TestSet);
            var metrics = mlContext.MulticlassClassification.Evaluate(transformedTestData, labelColumnName: "Label", predictedLabelColumnName: "PredictedLabel");

            Console.WriteLine($"MacroAccuracy: {metrics.MacroAccuracy:F2}");
            Console.WriteLine($"MicroAccuracy: {metrics.MicroAccuracy:F2}");
            Console.WriteLine($"LogLoss: {metrics.LogLoss:F2}");

            while (true)
            {
                Console.WriteLine("Select one option:\n1. Manual \n2. Read from file");
                string response = Console.ReadLine();
                if (response == "1")
                {
                    Console.WriteLine("Log message structure: [2026-03-30 10:00:31] WARN CPU usage high");
                    string userInput = Console.ReadLine();

                    var logMessage = ParseMessage(userInput,"prediction");
                    
                    PredictOutcome(mlContext, predictionEngine, logMessage);
                }
                else if (response == "2")
                {
                    var parsedFile = ParseLogFile("data.txt", "prediction");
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
                else Console.WriteLine("Invalid input, try again.");
            }           
        }
        
        private static ITransformer TrainModel(MLContext mlContext, IDataView dataView)
        {
            var pipeline = mlContext.Transforms.Conversion.MapValueToKey(outputColumnName: "Label", inputColumnName: nameof(LogEntry.MessageType))
                .Append(mlContext.Transforms.Text.FeaturizeText(outputColumnName: "MessageFeaturized", inputColumnName: nameof(LogEntry.Message)))
                .Append(mlContext.Transforms.Concatenate("Features", "MessageFeaturized"))
                .Append(mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy(labelColumnName: "Label", featureColumnName: "Features"))
                .Append(mlContext.Transforms.Conversion.MapKeyToValue(inputColumnName: "PredictedLabel", outputColumnName: "PredictedLabel"));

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

        private static void PredictOutcome(MLContext mlContext, PredictionEngine<LogEntry, LogAnalyzedOutput> predictionEngine ,LogEntry logEntry)
        {
            LogAnalyzedOutput prediction = predictionEngine.Predict(logEntry);

            Console.WriteLine(prediction.PredictedLabel.Equals(logEntry.MessageType.ToLower()) ? "It is not anomaly" : "It is anomaly");
            Console.WriteLine("Type should be: " + prediction.PredictedLabel);
        }

        private static List<LogEntry> ParseLogFile(string directory, string type)
        {
            List<LogEntry> EntryArray = new List<LogEntry>();
            using StreamReader sr = new StreamReader(directory);
            string line = sr.ReadLine();

            while (line != null)
            {
                if (!line.Equals("MessageType,Message,IsAnomaly")){
                    LogEntry newLogRow = ParseMessage(line,type);
                    EntryArray.Add(newLogRow);
                }
                line = sr.ReadLine();
            }
            return EntryArray;
        }

        private static LogEntry ParseMessage(string logLine, string type)
        {
            LogEntry newLogRow = new LogEntry();

            if (type.Equals("training"))
            {
                string[] parsedLine = logLine.Split(",");
                newLogRow = new LogEntry
                {
                    MessageType = parsedLine[0].ToLower(),
                    Message = parsedLine[1],
                    IsError = parsedLine[2] == "0" ? false : true
                };
            }
            else
            {
                int messageTypeLength = logLine.IndexOf(' ');
                string messageType = logLine.Substring(0, messageTypeLength).Trim().ToLower();

                string message = logLine.Substring(messageTypeLength, logLine.Length - messageTypeLength);

                newLogRow = new LogEntry
                {
                    MessageType = messageType.ToLower(),
                    Message = message,
                    IsError = false  //not used
                };
            }

            return newLogRow;
        }
    }
}