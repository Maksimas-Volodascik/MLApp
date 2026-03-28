namespace MLApp
{
    internal class Program
    {
        static void Main(string[] args)
        {
            //Load sample data
            var sampleData = new SentimentModel.ModelInput()
            {
                Col0 = @"Lithuania",
                Col1 = @"Tele2",
            };

            //Load model and predict output
            var result = SentimentModel.Predict(sampleData);

            Console.WriteLine("Machine result:" + result.PredictedLabel);
        }
    }
}
