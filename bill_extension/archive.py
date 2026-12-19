"""Recover recognized and awarded competitive par from Treasury's historical addenda."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
from datetime import datetime
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
from time import sleep
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
INDEX_URL = 'https://treasurydirect.gov/auctions/auction-previous-announcements-results/additional-results-press-releases/'
ARCHIVE = HERE / 'archive_pdfs'
FIELDS = ('primary_dealer', 'direct_bidder', 'indirect_bidder', 'comp')
LABELS = ('Primary Dealer', 'Direct Bidder', 'Indirect Bidder', 'Total Competitive')
KEY = ('auction_date', 'cusip')


class Index(HTMLParser):
    def __init__(self):
        super().__init__()
        self.data = []
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == 'tr':
            self.row = {'cells': [], 'link': None}
        elif tag == 'td' and self.row is not None:
            self.cell = []
        elif tag == 'a' and self.row is not None:
            self.row['link'] = dict(attrs).get('href')

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == 'td' and self.cell is not None and self.row is not None:
            self.row['cells'].append(''.join(self.cell).strip())
            self.cell = None
        elif tag == 'tr' and self.row is not None:
            self.data.append(self.row)
            self.row = None


def manifest():
    parser = Index()
    parser.feed((HERE / 'additional_results_index.html').read_text(encoding='utf-8'))
    rows = []
    for row in parser.data:
        if len(row['cells']) < 3 or not row['link']:
            continue
        date, term, cusip = row['cells'][:3]
        if not re.fullmatch(r'\d{2}/\d{2}/\d{4}', date) or not re.fullmatch(r'\d+-Week Bill', term, re.I):
            continue
        url = urljoin(INDEX_URL, row['link'])
        parsed = urlsplit(url)
        if (parsed.scheme != 'https' or parsed.netloc not in ('treasurydirect.gov', 'www.treasurydirect.gov')
                or not re.fullmatch(r'/instit/annceresult/press/preanre/20\d\d/[A-Za-z0-9_]+\.pdf',
                                    parsed.path, re.I)):
            raise ValueError(f'Unexpected official PDF URL: {url}')
        rows.append({'auction_date': datetime.strptime(date, '%m/%d/%Y').date().isoformat(),
                     'cusip': cusip, 'term': term, 'url': url})
    rows = [dict(values) for values in dict.fromkeys(tuple(row.items()) for row in rows)]
    if not rows or len({tuple(row[k] for k in KEY) for row in rows}) != len(rows):
        raise ValueError('Empty or nonunique archive index')
    return rows


def pdf_path(url):
    return ARCHIVE / Path(urlsplit(url).path).name.lower()


def download(url):
    path = pdf_path(url)
    if path.exists() and path.read_bytes().startswith(b'%PDF'):
        return None
    error = None
    for attempt in range(3):
        try:
            request = Request(url, headers={'User-Agent': 'Treasury auction academic replication/1.0'})
            with urlopen(request, timeout=20) as response:
                data = response.read()
            if not data.startswith(b'%PDF'):
                raise ValueError('Response was not a PDF')
            path.write_bytes(data)
            return None
        except (OSError, ValueError) as exc:
            error = str(exc)
            if attempt < 2:
                sleep(1 + attempt)
    return {'url': url, 'error': error}


def parse_addendum(task):
    url, rows = task
    sys.path.insert(0, str(HERE / '.pdf_parser'))
    from pypdf import PdfReader

    path = pdf_path(url)
    if not path.exists():
        return [], [dict(row, reason='PDF unavailable') for row in rows]
    reader = PdfReader(path)
    body = '\n'.join(page.extract_text(extraction_mode='layout') for page in reader.pages)
    sections = re.split(r'(?im)^[ \t]*CUSIP[ \t]*:?[ \t]*([0-9A-Z]{6}[ \t]*[0-9A-Z]{3})\b', body)
    blocks = {re.sub(r'\s+', '', key): block for key, block in zip(sections[1::2], sections[2::2])}
    parsed, issues = [], []
    for row in rows:
        block = blocks.get(row['cusip'], '')
        if not block:
            issues.append(dict(row, reason='Missing CUSIP in release text'))
            continue
        if re.search(r'amounts\s+in\s+thousands', block, re.I):
            multiplier = 1000
        elif re.search(r'amounts\s+in\s+dollars', block, re.I):
            multiplier = 1
        else:
            issues.append(dict(row, reason='No par units in release text'))
            continue
        result = dict(row)
        for field, label in zip(FIELDS, LABELS):
            line = re.search(rf'^[ \t]*{label}[1-3]?\b([^\n]*)', block, re.M | re.I)
            trailing = line.group(1).replace('$', ' ') if line else ''
            values = re.findall(r'(?<!\S)([\d,]+)(?!\S)', trailing)
            if len(values) != 2:
                issues.append(dict(row, reason=f'Unrecognized {label} competitive fields'))
                break
            for kind, value in zip(('tendered', 'accepted'), values):
                result[f'{field}_{kind}'] = multiplier * int(value.replace(',', ''))
        else:
            parsed.append(result)
    return parsed, issues


def run(do_download, do_extract, workers):
    rows = manifest()
    sources = defaultdict(list)
    for row in rows:
        sources[row['url']].append(row)
    print(f'{len(rows)} indexed regular bills in {len(sources)} linked PDFs', flush=True)
    if do_download:
        ARCHIVE.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=min(workers, 6)) as pool:
            errors = [value for value in pool.map(download, sorted(sources)) if value]
        (HERE / 'download_issues.json').write_text(json.dumps(errors, indent=2) + '\n', encoding='utf-8')
        print(f'{len(sources) - len(errors)} PDFs downloaded or already present', flush=True)
    if do_extract:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            outputs = list(pool.map(parse_addendum, sorted(sources.items()), chunksize=8))
        converted = [row for ready, _ in outputs for row in ready]
        issues = [row for _, errors in outputs for row in errors]
        if not converted:
            raise ValueError('No releases yielded a matching bidder table')
        with (HERE / 'early_bidder_tables.csv').open('w', encoding='utf-8', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=list(converted[0]))
            writer.writeheader()
            writer.writerows(sorted(converted, key=lambda row: tuple(row[k] for k in KEY)))
        (HERE / 'parse_issues.json').write_text(json.dumps(issues, indent=2) + '\n', encoding='utf-8')
        print(f'{len(converted)} bill bidder tables decoded, {len(issues)} unmatched', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--extract', action='store_true')
    parser.add_argument('--workers', type=int, default=12)
    options = parser.parse_args()
    run(options.download, options.extract, options.workers)
