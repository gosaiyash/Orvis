import sys
from collections import Counter
from orvis.core.config import Config
from orvis.knowledge.crawler import Crawler

def main():
    print("Loading Orvis config...")
    config = Config.load()
    
    print("Initializing Crawler...")
    crawler = Crawler(config)
    
    print("\nStarting scan. This may take a moment depending on the search roots...")
    print(f"Search roots: {config.roots.search}")
    print("-" * 50)
    
    ext_counts = Counter()
    total_files = 0
    
    # We will just scan and tally up the extensions, not actually parse them
    try:
        for filepath in crawler.scan():
            ext = filepath.suffix.lower()
            ext_counts[ext] += 1
            total_files += 1
            
            # Print occasional progress
            if total_files % 1000 == 0:
                print(f"Scanned {total_files} files...")
                
    except KeyboardInterrupt:
        print("\nScan interrupted by user.")
        
    print("\nScan Complete!")
    print("-" * 50)
    print(f"Total supported files found: {total_files}")
    print("\nBreakdown by Extension:")
    for ext, count in ext_counts.most_common():
        print(f"  {ext}: {count}")

if __name__ == "__main__":
    main()
