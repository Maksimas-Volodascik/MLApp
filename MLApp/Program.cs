using Microsoft.ML;
using System.Diagnostics;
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

            var logMessage = new LogEntry { MessageType = "Warning", Message = "Server crashed" };
            var predictionEngine = mlContext.Model.CreatePredictionEngine<LogEntry, LogAnalyzedOutput>(trainedModel);
            PredictOutcome(mlContext, predictionEngine, logMessage);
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
            var regex = new Regex(@"\[(?<timestamp>.*?)\]\s(?<type>\w+)\s(?<message>.*)");
            string line = sr.ReadLine();

            while (line != null)
            { //log structure: [2026-03-30 10:00:31] WARN CPU usage high
                string timestamp = line.Substring(0, 19); //not used for anything at the moment

                int infoStart = timestamp.Length + 1;
                int infoEnd = line.IndexOf(' ', infoStart);
                string messageType = line.Substring(infoStart, infoEnd - infoStart).Trim().ToUpper();

                string message = line.Substring(infoEnd + 1).Trim();

                LogEntry newLogRow = new LogEntry
                {
                    MessageType = messageType,
                    Message = message,
                    IsError = messageType == "ERROR" ? true : false
                };

                EntryArray.Add(newLogRow);

                line = sr.ReadLine();
            }
            return EntryArray;
        }
    }
}
