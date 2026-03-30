using Microsoft.ML;
using System.Diagnostics;
using System.Reflection;

namespace MLApp
{
    internal class Program
    {
        static void Main(string[] args)
        {
            StreamReader sr = new StreamReader(@"..\..\..\sample_log.txt");
            List<LogEntry> EntryArray = new List<LogEntry>();

            string line = sr.ReadLine();

            while(line != null)
            { //log structure: [2026-03-30 10:00:31] WARN CPU usage high
                string timestamp = line.Substring(0, 19); //will be used later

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

                Console.WriteLine("Timestamp: " + timestamp);
                Console.WriteLine("Row Type: " + messageType);
                Console.WriteLine("Message : " + message + "\n");

                line = sr.ReadLine();
            }

            var mlContext = new MLContext();
            IDataView dataView = mlContext.Data.LoadFromEnumerable(EntryArray);

            var pipeline = mlContext.Transforms.Text.FeaturizeText(
                    outputColumnName: "Message",
                    inputColumnName: nameof(LogEntry.Message))
                .Append(mlContext.Transforms.Categorical.OneHotEncoding(
                    outputColumnName: "MessageType",
                    inputColumnName: nameof(LogEntry.MessageType)))
                .Append(mlContext.Transforms.Concatenate(
                    "Features", "Message", "MessageType"))
                .Append(mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(
                    labelColumnName: nameof(LogEntry.IsError),
                    featureColumnName: "Features"));

            var trainedModel = pipeline.Fit(dataView); //train model

            string modelFolder = "Models";
            if (!Directory.Exists(modelFolder))
                Directory.CreateDirectory(modelFolder);

            string modelPath = Path.Combine(modelFolder, "LogAnalyzerModel.zip");
            mlContext.Model.Save(trainedModel, dataView.Schema, modelPath);

            var predEngine = mlContext.Model.CreatePredictionEngine<LogEntry, LogAnalyzedOutput>(trainedModel);

            var newLog = new LogEntry { MessageType = "Warning", Message = "Server crashed" };
            var prediction = predEngine.Predict(newLog);

            Console.WriteLine($"Anomaly: {prediction.IsAnomaly} (Score: {prediction.Probability:P2})");
        }
    }
}
