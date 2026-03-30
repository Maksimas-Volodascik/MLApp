using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace MLApp
{
    public class LogEntry
    {
        public string MessageType { get; set; }
        public string Message { get; set; }
        public bool IsError { get; set; }
    }
}
